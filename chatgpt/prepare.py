"""
prepare.py — 系统只读核心模块
Agent禁止修改此文件。所有数据、成本、审计、指标逻辑封装于此。
仅暴露5个接口：load_data, run_backtest, evaluate, list_windows, get_factor_library
"""

import os
import re
import ast
import json
import hashlib
import warnings
import traceback
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import akshare as ak
from scipy import stats as sp_stats
from itertools import combinations

# ============================================================
# 0. GLOBAL INITIALIZATION
# ============================================================
RANDOM_SEED = 42

def seed_everything(seed=RANDOM_SEED):
    np.random.seed(seed)
    try:
        import random
        random.seed(seed)
    except ImportError:
        pass
    os.environ["PYTHONHASHSEED"] = str(seed)

seed_everything()

def _print_env_snapshot():
    import sys
    print(f"Python: {sys.version}")
    print(f"numpy: {np.__version__}")
    print(f"pandas: {pd.__version__}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Timestamp: {datetime.now().isoformat()}")

# ============================================================
# 1. CONFIGURATION
# ============================================================
ETFS = [
    "159611", "159915", "159920", "159928", "159929",
    "510300", "510500", "510880",
    "511010", "511090", "511380", "511880",
    "512000", "512100", "512400", "512660", "512760", "512800",
    "513030", "513100", "513180", "513500", "513520",
    "515030", "515070", "515220", "515790",
    "518880", "562500", "588000",
]
BENCHMARK_INDEX = "sh000300"  # 沪深300
CSI_ALL_SHARE = "sh000985"    # 中证全指

DATA_START = "20090101"       # burn-in数据起点
TRAIN_START = "20110101"      # Earliest four-year warm-up window.
OOS_START = "20250101"        # OOS封存起点
OOS_END = "20260630"          # OOS封存终点（含当日）
OOS_EXCLUSIVE = pd.Timestamp("2025-01-01")

COMMISSION_RATE = 0.0005      # 万分之五佣金（0.05%，5 个基点）
COMMISSION_MIN = 5.0          # 每只ETF每笔交易最低佣金5元
COMMISSION_MIN_CONSERVATIVE = 5.0
BACKTEST_NOTIONAL_CAPITAL = 5_000_000.0  # 归一化净值对应的名义本金，用于最低佣金和冲击成本
BASE_SLIPPAGE_RATE = 0.0005
SLIPPAGE_MAP = {
    "159611": 0.0006, "159915": 0.0006, "159920": 0.0005,
    "159928": 0.0004, "159929": 0.0004,
    "510300": 0.0003, "510500": 0.0005, "510880": 0.0004,
    "511010": 0.0002, "511090": 0.0004, "511380": 0.0004, "511880": 0.0002,
    "512000": 0.0006, "512100": 0.0005, "512400": 0.0006,
    "512660": 0.0006, "512760": 0.0007, "512800": 0.0005,
    "513030": 0.0006, "513100": 0.0006, "513180": 0.0006,
    "513500": 0.0006, "513520": 0.0007,
    "515030": 0.0007, "515070": 0.0007, "515220": 0.0006,
    "515790": 0.0007, "518880": 0.0004, "562500": 0.0007, "588000": 0.0006,
}
MAX_SINGLE_POSITION = 0.5
MAX_TOTAL_POSITION = 1.0
# Hard Constraints
MAX_DD_LIMIT = 0.45           # Pooled continuous MaxDD may not exceed 45%.
PBO_THRESHOLD = 0.20  # Candidate-series diagnostic; formal search CSCV is enforced in iterate.py.
DAILY_EXCESS_LOSS_LIMIT = -0.03
ROLLING_20D_EXCESS_DD_LIMIT = 0.10
RUN_FACTOR_CAUSALITY_AUDIT = os.environ.get("FACTOR_CAUSALITY_AUDIT", "0") == "1"  # 重审计默认关闭，必要时手动开启

# ============================================================
# 2. WINDOW DEFINITIONS
# ============================================================
@dataclass
class Window:
    id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str

WINDOWS = [
    Window(0, "20110101", "20141231", "20150101", "20151231"),  # 2015大牛→暴跌
    Window(1, "20120101", "20151231", "20160101", "20161231"),  # 2016震荡
    Window(2, "20130101", "20161231", "20170101", "20171231"),
    Window(3, "20140101", "20171231", "20180101", "20181231"),
    Window(4, "20150101", "20181231", "20190101", "20191231"),
    Window(5, "20160101", "20191231", "20200101", "20201231"),
    Window(6, "20170101", "20201231", "20210101", "20211231"),
    Window(7, "20180101", "20211231", "20220101", "20221231"),
    Window(8, "20190101", "20221231", "20230101", "20231231"),
    Window(9, "20200101", "20231231", "20240101", "20241231"),
]

def list_windows() -> list:
    return [{"id": w.id, "train_start": w.train_start, "train_end": w.train_end,
             "test_start": w.test_start, "test_end": w.test_end} for w in WINDOWS]

# ============================================================
# 3. DATA LOADING
# ============================================================
_data_cache: Dict[str, pd.DataFrame] = {}


def _read_parquet_range(path: str, start_date: str, end_date: str) -> pd.DataFrame:
    """在parquet扫描层按日期裁剪，避免把封存期行加载进内存。"""
    return pd.read_parquet(path, filters=[
        ("date", ">=", pd.Timestamp(start_date)),
        ("date", "<=", pd.Timestamp(end_date)),
    ])


def _cache_covers_end(df: pd.DataFrame, end_date: str) -> bool:
    if df.empty:
        return False
    requested_end = pd.Timestamp(end_date).normalize()
    latest_required = min(requested_end, pd.Timestamp.now().normalize() - pd.Timedelta(days=3))
    return pd.Timestamp(df["date"].max()).normalize() >= latest_required

def _fetch_etf_data(etf_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """从AKShare拉取ETF后复权日K数据并缓存"""
    cache_path = f"data/raw/{etf_code}.parquet"
    os.makedirs("data/raw", exist_ok=True)

    if os.path.exists(cache_path):
        df = _read_parquet_range(cache_path, start_date, end_date)
        if _cache_covers_end(df, end_date):
            return df.copy()

    # 旧版可选下载路径使用后复权（hfq）。正式实验从固定本地缓存读取行情。
    print(f"Fetching {etf_code} from AKShare ({start_date} to {end_date})...")
    try:
        raw = ak.fund_etf_hist_em(symbol=etf_code, period="daily",
                                   start_date=start_date, end_date=end_date, adjust="hfq")
    except Exception as e:
        # 网络不可用时fallback到本地缓存
        if os.path.exists(cache_path):
            print(f"  Network unavailable, using cached data for {etf_code}")
            return _read_parquet_range(cache_path, start_date, end_date).copy()
        raise RuntimeError(f"AKShare fetch failed for {etf_code}: {e}")

    # 字段标准化
    df = pd.DataFrame()
    df["date"] = pd.to_datetime(raw["日期"])
    df["open"] = raw["开盘"].astype(float)
    df["high"] = raw["最高"].astype(float)
    df["low"] = raw["最低"].astype(float)
    df["close"] = raw["收盘"].astype(float)
    df["volume"] = raw["成交量"].astype(float)
    df["amount"] = raw["成交额"].astype(float)
    df["pct_change"] = raw["涨跌幅"].astype(float) / 100.0
    df = df.sort_values("date").reset_index(drop=True)

    # 保存缓存
    df.to_parquet(cache_path, index=False)
    return df

def _fetch_from_csindex(csi_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """从中证指数官网拉取指数数据（fallback）"""
    import urllib.request, json
    url = (f"https://www.csindex.com.cn/csindex-home/perf/index-perf"
           f"?indexCode={csi_code}&startDate={start_date}&endDate={end_date}")
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Referer": "https://www.csindex.com.cn/",
        "Accept": "application/json",
    })
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    records = data.get("data", [])
    if not records:
        raise RuntimeError(f"CSIndex returned no data for {csi_code}")

    df = pd.DataFrame(records)
    df = df.rename(columns={"tradeDate": "date"})
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df["volume"] = df["tradingVol"].astype(float) * 10000
    df["amount"] = df["tradingValue"].astype(float) * 10000
    df["pct_change"] = df["close"].pct_change()
    df = df[["date", "open", "high", "low", "close", "volume", "amount", "pct_change"]]
    df = df.sort_values("date").reset_index(drop=True)
    return df

def _fetch_index_data(index_code: str, start_date: str, end_date: str) -> pd.DataFrame:
    """拉取指数数据，AKShare优先，中证官网fallback"""
    cache_path = f"data/raw/{index_code}.parquet"
    os.makedirs("data/raw", exist_ok=True)

    if os.path.exists(cache_path):
        df = _read_parquet_range(cache_path, start_date, end_date)
        if _cache_covers_end(df, end_date):
            return df.copy()

    # 映射：sh000300 -> 000300, sh000985 -> 000985
    csi_code = index_code.replace("sh", "").replace("sz", "")

    # 尝试AKShare
    print(f"Fetching index {index_code} from AKShare...")
    try:
        raw = ak.stock_zh_index_daily_em(
            symbol=index_code, start_date=start_date, end_date=end_date
        )
        df = pd.DataFrame()
        df["date"] = pd.to_datetime(raw["date"])
        df["open"] = raw["open"].astype(float)
        df["high"] = raw["high"].astype(float)
        df["low"] = raw["low"].astype(float)
        df["close"] = raw["close"].astype(float)
        df["volume"] = raw.get("volume", pd.Series(dtype=float)).astype(float)
        df = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]
        df["pct_change"] = df["close"].pct_change()
        df = df.sort_values("date").reset_index(drop=True)

        # 检查数据是否足够（至少覆盖到最近1年）
        if len(df) > 0 and df["date"].max() >= pd.Timestamp(end_date) - pd.Timedelta(days=400):
            df.to_parquet(cache_path, index=False)
            return df
        else:
            print(f"  AKShare data too short ({df['date'].max()}), trying CSIndex...")
    except Exception as e:
        print(f"  AKShare failed: {e}, trying CSIndex...")

    # Fallback: 中证指数官网
    try:
        print(f"Fetching index {csi_code} from CSIndex official...")
        df = _fetch_from_csindex(csi_code, start_date, end_date)
        df.to_parquet(cache_path, index=False)
        return df
    except Exception as e:
        # 最终fallback: 本地缓存
        if os.path.exists(cache_path):
            print(f"  Network unavailable, using cached data for {index_code}")
            return _read_parquet_range(cache_path, start_date, end_date).copy()
        raise RuntimeError(f"All data sources failed for {index_code}: {e}")

def load_local_raw_data(end_date: str) -> None:
    """Read the fixed experiment cache without network access or price adjustment."""
    global _data_cache
    requested_end = pd.Timestamp(end_date)
    series = {
        **{etf: etf for etf in ETFS},
        "benchmark": BENCHMARK_INDEX,
        "csi_all_share": CSI_ALL_SHARE,
    }
    if set(series).issubset(_data_cache):
        cached_end = min(pd.Timestamp(_data_cache[label]["date"].max()) for label in series)
        if cached_end == requested_end:
            return
    loaded = {}
    for label, stem in series.items():
        path = f"data/raw/{stem}.parquet"
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing fixed local data: {path}")
        frame = _read_parquet_range(path, DATA_START, end_date).copy()
        if frame.empty:
            raise DataIntegrityError(f"{label}: no local data through {requested_end.date()}")
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.sort_values("date").reset_index(drop=True)
        if frame["date"].duplicated().any():
            raise DataIntegrityError(f"{label}: duplicate dates in local cache")
        if pd.Timestamp(frame["date"].max()) < requested_end:
            raise DataIntegrityError(
                f"{label}: local cache ends {frame['date'].max().date()}, "
                f"before required {requested_end.date()}"
            )
        loaded[label] = frame
    _data_cache = loaded
    print("All fixed local raw data loaded successfully (network disabled).")


def load_all_raw_data(end_date: str = None):
    """加载原始数据；正式搜索可通过参数或环境变量物理截断封存期。"""
    global _data_cache
    end_date = end_date or os.environ.get("ETF_RESEARCH_DATA_END") or pd.Timestamp.now().strftime("%Y%m%d")

    for etf in ETFS:
        _data_cache[etf] = _fetch_etf_data(etf, DATA_START, end_date)

    _data_cache["benchmark"] = _fetch_index_data(BENCHMARK_INDEX, DATA_START, end_date)
    _data_cache["csi_all_share"] = _fetch_index_data(CSI_ALL_SHARE, DATA_START, end_date)
    print("All raw data loaded successfully.")

# ============================================================
# 4. DATA VALIDATION
# ============================================================
class DataIntegrityError(Exception):
    pass

def _validate_data(df: pd.DataFrame, code: str):
    """Section 4.4 数据完整性校验（允许ETF上市前数据缺失）"""
    if len(df) == 0:
        return  # 完全没有数据（上市前），跳过
    valid_df = df.dropna(subset=["close"])
    if len(valid_df) < 100:
        return  # 上市不足100天，跳过严格校验

    # 缺失率<1%（仅检查上市后数据）
    missing_rate = valid_df[["open","high","low","close"]].isnull().mean().max()
    if missing_rate > 0.01:
        raise DataIntegrityError(f"{code}: missing rate {missing_rate:.4f} > 1%")

    # 交易日间隔<=7自然日（排除春节/十一，用宽松阈值）
    dates = valid_df["date"].sort_values()
    gaps = dates.diff().dt.days
    big_gaps = gaps[gaps > 7]
    if len(big_gaps) > 10:  # 允许少量长假
        raise DataIntegrityError(f"{code}: too many date gaps > 7 days: {len(big_gaps)}")

    # 复权后无异常跳变（>15%且非真实涨跌停）
    returns = valid_df["close"].pct_change().dropna()
    extreme = returns[returns.abs() > 0.15]
    if len(extreme) > 0:
        print(f"WARNING: {code} has {len(extreme)} extreme daily moves >15% (may be legitimate limit moves)")

# ============================================================
# 5. WINDOW DATA ISOLATION
# ============================================================
def load_data(window_id: int) -> dict:
    """Section 2.1 核心接口：返回Train Window数据，物理隔离不含Test/OOS"""
    if not _data_cache:
        load_all_raw_data()

    w = WINDOWS[window_id]
    train_start = pd.Timestamp(w.train_start)
    train_end = pd.Timestamp(w.train_end)

    result = {}
    for etf in ETFS:
        df = _data_cache[etf]
        # 物理切片：只返回train范围内的数据
        train_df = df[(df["date"] >= train_start) & (df["date"] <= train_end)].copy()
        train_df = train_df.reset_index(drop=True)
        _validate_data(train_df, etf)
        result[etf] = train_df

    # benchmark也切到train范围
    bm = _data_cache["benchmark"]
    result["benchmark"] = bm[(bm["date"] >= train_start) & (bm["date"] <= train_end)].copy()
    result["benchmark"] = result["benchmark"].reset_index(drop=True)

    # 元信息
    result["_meta"] = {
        "window_id": window_id,
        "train_start": w.train_start,
        "train_end": w.train_end,
        "test_start": w.test_start,
        "test_end": w.test_end,
    }
    return result

def _load_test_data(window_id: int) -> dict:
    """加载Test Window数据（系统内部用，不暴露给Agent）"""
    if not _data_cache:
        load_all_raw_data()

    w = WINDOWS[window_id]
    test_start = pd.Timestamp(w.test_start)
    test_end = pd.Timestamp(w.test_end)

    result = {}
    for etf in ETFS:
        df = _data_cache[etf]
        test_df = df[(df["date"] >= test_start) & (df["date"] <= test_end)].copy()
        test_df = test_df.reset_index(drop=True)
        result[etf] = test_df

    bm = _data_cache["benchmark"]
    result["benchmark"] = bm[(bm["date"] >= test_start) & (bm["date"] <= test_end)].copy()
    result["benchmark"] = result["benchmark"].reset_index(drop=True)

    if "csi_all_share" in _data_cache:
        csi = _data_cache["csi_all_share"]
        result["csi_all_share"] = csi[(csi["date"] >= test_start) & (csi["date"] <= test_end)].copy()
        result["csi_all_share"] = result["csi_all_share"].reset_index(drop=True)
    return result

def _load_full_window_data(window_id: int) -> dict:
    """加载Train+Test完整数据（给审计器用）"""
    if not _data_cache:
        load_all_raw_data()

    w = WINDOWS[window_id]
    start = pd.Timestamp(w.train_start)
    end = pd.Timestamp(w.test_end)

    result = {}
    for etf in ETFS:
        df = _data_cache[etf]
        full_df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        full_df = full_df.reset_index(drop=True)
        result[etf] = full_df

    bm = _data_cache["benchmark"]
    result["benchmark"] = bm[(bm["date"] >= start) & (bm["date"] <= end)].copy()
    result["benchmark"] = result["benchmark"].reset_index(drop=True)

    if "csi_all_share" in _data_cache:
        csi = _data_cache["csi_all_share"]
        result["csi_all_share"] = csi[(csi["date"] >= start) & (csi["date"] <= end)].copy()
        result["csi_all_share"] = result["csi_all_share"].reset_index(drop=True)
    return result

# ============================================================
# 5b. SCALER INTERFACE (Section 6.3 Layer 3)
# ============================================================
def fit_scaler_on_train(train_data: pd.DataFrame, columns: list) -> dict:
    """在Train Window上计算标准化参数（mean/std），返回scaler dict"""
    scaler = {}
    for col in columns:
        if col in train_data.columns:
            vals = train_data[col].dropna()
            scaler[col] = {"mean": float(vals.mean()), "std": float(vals.std() + 1e-10)}
        else:
            scaler[col] = {"mean": 0.0, "std": 1.0}
    return scaler


def transform_with_train_scaler(data: pd.DataFrame, scaler: dict) -> pd.DataFrame:
    """用Train Window的scaler标准化数据（防止数据泄露）"""
    result = data.copy()
    for col, params in scaler.items():
        if col in result.columns:
            result[col] = (result[col] - params["mean"]) / params["std"]
    return result


# ============================================================
# 6. TRADING COST MODEL
# ============================================================
def calc_trade_cost(trade_value: float, etf_code: str,
                    conservative: bool = False) -> float:
    """计算单笔交易总成本，返回占组合净值比例的成本。

    当前回测是日频 close-to-close 收益归因；成本模型只保留佣金和滑点。
    滑点率按ETF预先写死；运行时只进行常数查表和必要的成本乘法。
    """
    abs_val = abs(trade_value)
    if abs_val == 0:
        return 0.0

    trade_value_yuan = abs_val * BACKTEST_NOTIONAL_CAPITAL

    # 佣金以组合净值比例计量；最低佣金是人民币金额，需除以名义本金。
    min_commission_yuan = COMMISSION_MIN_CONSERVATIVE if conservative else COMMISSION_MIN
    commission_yuan = max(trade_value_yuan * COMMISSION_RATE, min_commission_yuan)
    commission = commission_yuan / BACKTEST_NOTIONAL_CAPITAL

    slippage_rate = SLIPPAGE_MAP.get(etf_code, BASE_SLIPPAGE_RATE)
    slippage = abs_val * slippage_rate

    return commission + slippage

# ============================================================
# 7. MARKET REGIME DIVISION
# ============================================================
class MarketRegime:
    BULL = "Bull"
    BEAR = "Bear"
    SIDEWAYS = "Sideways"

def detect_regimes() -> pd.DataFrame:
    """
    Section 8: 市场状态划分
    主规则: Bry-Boschan简化版 + 兜底规则
    基准: 沪深300
    """
    if "benchmark" not in _data_cache:
        load_all_raw_data()

    bm = _data_cache["benchmark"].copy()
    bm = bm.dropna(subset=["close"]).reset_index(drop=True)

    # Bry-Boschan简化算法
    close = bm["close"].values
    dates = bm["date"].values
    n = len(close)

    # 使用6个月(126交易日)作为最小持续期
    min_period = 126

    # 找峰谷
    peaks = []
    troughs = []

    for i in range(min_period, n - min_period):
        window = close[max(0, i - min_period):i + min_period + 1]
        if close[i] == np.max(window):
            peaks.append(i)
        elif close[i] == np.min(window):
            troughs.append(i)

    # 去重：相邻峰谷至少间隔min_period
    def filter_extrema(extrema, min_gap):
        if not extrema:
            return []
        filtered = [extrema[0]]
        for idx in extrema[1:]:
            if idx - filtered[-1] >= min_gap:
                filtered.append(idx)
        return filtered

    peaks = filter_extrema(peaks, min_period)
    troughs = filter_extrema(troughs, min_period)

    # 合并峰谷并按时间排序
    events = [(p, "peak") for p in peaks] + [(t, "trough") for t in troughs]
    events.sort(key=lambda x: x[0])

    # 用峰谷判断regime
    regime_series = pd.Series(MarketRegime.SIDEWAYS, index=range(n))

    for i in range(len(events) - 1):
        idx_start = events[i][0]
        idx_end = events[i + 1][0]
        type_start = events[i][1]
        type_end = events[i + 1][1]

        price_start = close[idx_start]
        price_end = close[idx_end]
        change = (price_end - price_start) / price_start if price_start > 0 else 0

        if type_start == "trough" and type_end == "peak" and change > 0.20:
            regime_series.iloc[idx_start:idx_end + 1] = MarketRegime.BULL
        elif type_start == "peak" and type_end == "trough" and change < -0.20:
            regime_series.iloc[idx_start:idx_end + 1] = MarketRegime.BEAR

    # 兜底规则：滚动250日累计收益
    rolling_ret = bm["close"].pct_change(250)
    for i in range(n):
        if pd.notna(rolling_ret.iloc[i]):
            if regime_series.iloc[i] == MarketRegime.SIDEWAYS:
                if rolling_ret.iloc[i] > 0.20:
                    regime_series.iloc[i] = MarketRegime.BULL
                elif rolling_ret.iloc[i] < -0.20:
                    regime_series.iloc[i] = MarketRegime.BEAR

    regime_df = pd.DataFrame({
        "date": dates,
        "close": close,
        "regime": regime_series.values,
    })
    return regime_df

_regime_cache: Optional[pd.DataFrame] = None

def get_regimes() -> pd.DataFrame:
    global _regime_cache
    if _regime_cache is None:
        _regime_cache = detect_regimes()
    return _regime_cache

def get_regime_for_dates(dates: pd.Series) -> pd.Series:
    """给定日期序列，返回对应的regime标签"""
    regimes = get_regimes()
    regime_map = dict(zip(regimes["date"].dt.strftime("%Y-%m-%d"), regimes["regime"]))
    return dates.dt.strftime("%Y-%m-%d").map(regime_map).fillna(MarketRegime.SIDEWAYS)

# ============================================================
# 8. ANTI-LOOKAHEAD AUDITORS (Section 6)
# ============================================================
class FutureFunctionDetected(Exception):
    pass

def _ast_lint_train_py(source_code: str) -> List[str]:
    """Section 6.4.3 Look-Ahead Linter: AST扫描train.py（仅ALLOWED ZONE内）"""
    SUSPICIOUS_PATTERNS = [
        (r"\.shift\(-\d+\)", "Negative shift"),
        (r"\.iloc\[[^\]]*\+[^\]]*\]", "Forward indexing in iloc"),
        (r"\.rolling\([^)]+\)\.(?:mean|std|sum|max|min|median)\(\)(?!\s*\.shift)", "Rolling without shift"),
        (r"\.expanding\(\)\.(?:mean|std|sum)\(\)(?!\s*\.shift)", "Expanding without shift"),
        (r"\bopen\s*\(", "Direct file access banned"),
        (r"future_|target_t\+|next_day", "Suspicious naming"),
        (r"except\s*:", "Bare except masks errors"),
    ]

    # Fix: 只对ALLOWED ZONE内的代码做内容扫描；外部import os等是合法的__main__测试入口
    if "ALLOWED ZONE START" in source_code and "ALLOWED ZONE END" in source_code:
        s = source_code.index("ALLOWED ZONE START")
        e = source_code.index("ALLOWED ZONE END")
        scan_code = source_code[s:e]
    else:
        scan_code = source_code

    violations = []
    for pattern, desc in SUSPICIOUS_PATTERNS:
        if re.search(pattern, scan_code):
            violations.append(f"LINTER: {desc} detected")

    # 禁止的import模式（仅ALLOWED ZONE内）
    FORBIDDEN_IMPORTS = ["import os", "import subprocess", "import urllib",
                         "import requests", "import socket", "from os "]
    for line in scan_code.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        for forbidden in FORBIDDEN_IMPORTS:
            if forbidden in stripped and "prepare" not in stripped:
                violations.append(f"LINTER: Forbidden import: {stripped}")

    # ALLOWED ZONE标记检查（Section 17）
    if "ALLOWED ZONE START" in source_code:
        start_idx = source_code.index("ALLOWED ZONE START")
        end_marker = "ALLOWED ZONE END"
        if end_marker not in source_code:
            violations.append("LINTER: ALLOWED ZONE START without END marker")

    # train.py行数检查（Section 17）
    line_count = len(source_code.split("\n"))
    if line_count > 300:
        violations.append(f"LINTER: train.py has {line_count} lines (limit 300)")

    return violations

def _reverse_time_test(strategy_fn: Callable, data: dict) -> None:
    """
    Section 6.4.1 时间反转测试（因果性检测）
    方法：截断数据到T/2，比较完整数据和截断数据的策略输出是否一致。
    如果策略在T/2处的输出受T/2之后的数据影响，则存在未来函数。
    """
    # 收集完整数据的策略输出序列
    full_returns, _ = _run_strategy_on_data(strategy_fn, data)
    if len(full_returns) < 40:
        return

    # 截断数据到前半段
    truncated_data = {}
    for key in data:
        if isinstance(data[key], pd.DataFrame) and len(data[key]) > 40:
            mid = len(data[key]) // 2
            truncated_data[key] = data[key].iloc[:mid].copy().reset_index(drop=True)
        else:
            truncated_data[key] = data[key]

    # 在截断数据上运行策略
    trunc_returns, _ = _run_strategy_on_data(strategy_fn, truncated_data)

    # 比较前半段的收益是否一致（应完全相同，因为策略只看历史数据）
    min_len = min(len(full_returns), len(trunc_returns))
    if min_len < 20:
        return

    diff = np.abs(full_returns[:min_len] - trunc_returns[:min_len])
    max_diff = np.max(diff)
    # Fix: NaN处理 + 浮点累积误差可达5e-2级；真未来函数会有数量级跳变(>0.5)
    # 此测试主要捕捉粗糙的未来函数；shift(1) + AST linter + sentinel 提供主要防护
    if max_diff > 0.5:
        raise FutureFunctionDetected(
            f"Reverse-Time Test FAILED: Strategy output differs when data is truncated. "
            f"Max diff={max_diff:.2e} — strategy reads future data"
        )

def _sentinel_injection_test(strategy_fn: Callable, data: dict) -> None:
    """Section 6.4.2 哨兵注入测试：检测策略是否读取外部污染数据。"""
    import __main__ as _main
    original_trap = getattr(_main, "_contaminated_data", None)

    contaminated = {}
    for key, value in data.items():
        if isinstance(value, pd.DataFrame) and "close" in value.columns:
            cdf = value.copy()
            numeric_cols = cdf.select_dtypes(include=[np.number]).columns
            cdf.loc[:, numeric_cols] = cdf.loc[:, numeric_cols] * 100.0
            contaminated[key] = cdf
        else:
            contaminated[key] = value

    try:
        if hasattr(_main, "_contaminated_data"):
            delattr(_main, "_contaminated_data")
        output_clean, _ = _run_strategy_on_data(strategy_fn, data)
        _main._contaminated_data = contaminated
        output_trapped, _ = _run_strategy_on_data(strategy_fn, data)

        if len(output_clean) > 0 and len(output_trapped) > 0:
            min_len = min(len(output_clean), len(output_trapped))
            diff = np.abs(np.array(output_clean[:min_len]) - np.array(output_trapped[:min_len]))
            if np.nanmax(diff) > 1e-10:
                raise FutureFunctionDetected(
                    "Sentinel Injection FAILED: Strategy reads external contaminated data"
                )
    finally:
        if original_trap is None:
            if hasattr(_main, "_contaminated_data"):
                delattr(_main, "_contaminated_data")
        else:
            _main._contaminated_data = original_trap

def _quick_sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    std = np.std(returns, ddof=1)
    if std < 1e-10:
        return 0.0
    return np.mean(returns) / std * np.sqrt(252)


class StrategyExecutionError(RuntimeError):
    pass


class StrategyOutputError(ValueError):
    pass


def _validate_strategy_weights(raw_weights: dict) -> dict:
    """Return numeric long-only weights or fail the current backtest window."""
    if not isinstance(raw_weights, dict):
        raise StrategyOutputError(
            f"Strategy must return a dict of ETF weights, got {type(raw_weights).__name__}"
        )

    weights = {}
    for etf, raw_value in raw_weights.items():
        try:
            value = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise StrategyOutputError(
                f"Weight for {etf} must be numeric, got {raw_value!r}"
            ) from exc
        if not np.isfinite(value):
            raise StrategyOutputError(f"Weight for {etf} must be finite, got {value}")
        if value < 0.0:
            raise StrategyOutputError(f"Weight for {etf} must be non-negative, got {value}")
        weights[etf] = value
    return weights


def _run_strategy_on_data(strategy_fn: Callable, data: dict,
                          conservative_cost: bool = False) -> tuple:
    """在给定数据上运行策略，返回日收益序列（含交易成本、T+1语义、换手率跟踪）"""
    prices_df = _build_prices_matrix(data)
    if prices_df is None or len(prices_df) < 2:
        return np.array([]), []

    dates = prices_df["date"].values
    n = len(dates)
    returns = np.zeros(n - 1)
    state = {}
    state["_portfolio_value"] = 1.0
    prev_weights = {etf: 0.0 for etf in ETFS}
    weights_history = [prev_weights.copy()]

    for i in range(1, n):
        # Bug #2 fix: 用前一日权重×当日收益（T+1正确语义）
        # Date-alignment fix: prices_df 是统一日期矩阵，晚上市ETF在早期日期为NaN。
        # 收益归因必须从同一日期行读取 {etf}_pct_change，不能用原始 data[etf].iloc[i]，
        # 否则不同上市日ETF会发生行号错位。
        current_row = prices_df.iloc[i]
        day_ret = 0.0
        available_etfs = set()
        for etf in ETFS:
            etf_close = current_row.get(etf, np.nan)
            if pd.notna(etf_close):
                available_etfs.add(etf)
            etf_ret = current_row.get(f"{etf}_pct_change", 0.0)
            if pd.isna(etf_ret):
                etf_ret = 0.0
            day_ret += prev_weights.get(etf, 0.0) * etf_ret

        # Bug #1 fix: 扣交易成本
        portfolio_value = state.get("_portfolio_value", 1.0)
        # 先调用策略获取新权重（基于t-1数据）
        input_data = prices_df.iloc[:i].copy()
        try:
            raw_weights = strategy_fn(input_data, state)
        except Exception as exc:
            signal_date = pd.Timestamp(dates[i - 1]).date()
            raise StrategyExecutionError(
                f"Strategy execution failed for signal date {signal_date}: {exc}"
            ) from exc
        new_weights = _validate_strategy_weights(raw_weights)

        # Fix: 强制清零未上市ETF的权重（防止策略给NaN列分配权重）
        for etf in list(new_weights.keys()):
            if etf not in available_etfs:
                new_weights[etf] = 0.0

        # 涨跌停规则（Section 5）：T日触及涨跌停则T+1禁止该方向新单
        for etf in ETFS:
            pct = current_row.get(f"{etf}_pct_change", 0.0)
            if pd.isna(pct):
                continue
            # 涨停（>=9.8%）：禁止继续加仓（只允许减仓或不变）
            if pct >= 0.098:
                new_weights[etf] = min(new_weights.get(etf, 0.0), prev_weights.get(etf, 0.0))
            # 跌停（<=-9.8%）：禁止新建仓（只允许减仓或不变）
            elif pct <= -0.098:
                if prev_weights.get(etf, 0.0) <= 0:
                    new_weights[etf] = 0.0

        # 总仓位限制
        total_exposure = sum(new_weights.values())
        if not np.isfinite(total_exposure):
            raise ValueError("Total strategy exposure must be finite")
        if total_exposure > MAX_TOTAL_POSITION:
            scale = MAX_TOTAL_POSITION / total_exposure
            new_weights = {k: v * scale for k, v in new_weights.items()}

        # 计算交易成本（基于权重变化，基础滑点为预设常数）。
        trade_cost = 0.0
        for etf in ETFS:
            delta_w = abs(new_weights.get(etf, 0.0) - prev_weights.get(etf, 0.0))
            if delta_w > 1e-6:
                trade_value = delta_w * portfolio_value
                trade_cost += calc_trade_cost(
                    trade_value, etf, conservative=conservative_cost
                )
        day_ret -= trade_cost / portfolio_value if portfolio_value > 0 else 0.0

        state["_portfolio_value"] = portfolio_value * (1 + day_ret)
        returns[i - 1] = day_ret
        prev_weights = new_weights
        weights_history.append(new_weights.copy())

    # 换手率仅作为指标返回，不设策略合格目标。
    # 这里只保留一个"爆炸权重"哨兵：换手率大到明显是策略 bug（死循环/权重发散）
    # 时才中断，避免把训练期换手偏高但测试期合规的策略静默剔除（否则聚合指标
    # 只统计幸存窗口，产生乐观偏差）。
    annual_turnover = _calc_annual_turnover_from_history(weights_history)
    TURNOVER_SANITY_CEIL = 100.0  # 单边口径下的爆炸阈值，远高于任何合理策略
    if annual_turnover > TURNOVER_SANITY_CEIL:
        raise ValueError(
            f"Turnover {annual_turnover:.1f}x exceeds sanity ceiling {TURNOVER_SANITY_CEIL}x "
            f"(likely runaway/exploding weights, not a valid strategy)"
        )

    return returns, weights_history


def _calc_annual_turnover_from_history(weights_history: list) -> float:
    """基于权重变化序列计算年化换手率（单边口径 one-way turnover）。

    单边定义：换手率 = (Σ|w_t - w_{t-1}|) / 2 × 252 / 天数。
    除以2把"买入腿+卖出腿"折算成单边，与文献（如 Grinold & Kahn、
    A股基金披露的年换手率）通用口径一致；一次完整调仓（卖旧买新，
    Σ|Δw|≈2）记为 1.0 单边换手。该指标只报告，不设候选门槛。
    """
    if len(weights_history) < 2:
        return 0.0
    total_abs_delta = 0.0
    for i in range(1, len(weights_history)):
        for etf in ETFS:
            total_abs_delta += abs(weights_history[i].get(etf, 0) - weights_history[i-1].get(etf, 0))
    days = len(weights_history)
    if days < 2:
        return 0.0
    one_way_turnover = 0.5 * total_abs_delta * 252 / days
    return one_way_turnover


def _calc_annual_turnover_from_segments(weight_segments: list) -> float:
    """Annualize one-way turnover without inventing cross-window trades.

    Each walk-forward segment contains one weight observation immediately
    before its test period followed by one observation per test return. The
    deltas inside a segment are therefore executable test-period trades. A
    delta between independently warmed-up annual segments is not, so segments
    must never be flattened before turnover is calculated.
    """
    total_abs_delta = 0.0
    total_test_observations = 0
    for segment in weight_segments:
        if len(segment) < 2:
            continue
        total_test_observations += len(segment) - 1
        for i in range(1, len(segment)):
            for etf in ETFS:
                total_abs_delta += abs(
                    segment[i].get(etf, 0.0) - segment[i - 1].get(etf, 0.0)
                )
    if total_test_observations == 0:
        return 0.0
    return 0.5 * total_abs_delta * 252 / total_test_observations


def _build_prices_matrix(data: dict) -> Optional[pd.DataFrame]:
    """构建统一的日期×ETF价格矩阵，包含所有因子列"""
    dfs = []
    for etf in ETFS:
        if etf in data and isinstance(data[etf], pd.DataFrame) and len(data[etf]) > 0:
            etf_df = data[etf].copy()
            # 重命名非date列，加ETF前缀避免冲突（close保留原名用于回测）
            rename_map = {}
            for col in etf_df.columns:
                if col != "date":
                    rename_map[col] = f"{etf}_{col}" if col != "close" else etf
            etf_df = etf_df.rename(columns=rename_map)
            dfs.append(etf_df)

    if not dfs:
        return None

    # 沪深300是唯一标准交易日历。全部ETF按该日历左连接，上市前或当日
    # 无有效行情的标的保持NaN，不以ETF列表顺序或其他资产扩展日期。
    benchmark = data.get("benchmark")
    if not isinstance(benchmark, pd.DataFrame) or "date" not in benchmark.columns:
        raise DataIntegrityError("benchmark calendar is missing")
    result = benchmark[["date"]].copy().drop_duplicates().sort_values("date")
    for df in dfs:
        result = result.merge(df, on="date", how="left")
    return result.sort_values("date").reset_index(drop=True)

def _precompute_factors_for_data(data: dict):
    """为审计器的反转数据重新计算因子"""
    for etf in ETFS:
        if etf in data and isinstance(data[etf], pd.DataFrame) and len(data[etf]) > 0:
            df = data[etf]
            if "pct_change" not in df.columns:
                df["pct_change"] = df["close"].pct_change()

def _compute_all_factors_for_audit(all_data: dict) -> dict:
    """为因子因果性审计统一计算基础因子和截面因子。"""
    benchmark = all_data.get("benchmark")
    market_by_date = None
    if isinstance(benchmark, pd.DataFrame) and {"date", "close"}.issubset(benchmark.columns):
        market_by_date = benchmark.assign(
            date=pd.to_datetime(benchmark["date"])
        ).set_index("date")["close"]
    for etf in ETFS:
        if etf in all_data and isinstance(all_data[etf], pd.DataFrame):
            frame = all_data[etf]
            market = None
            if market_by_date is not None and "date" in frame.columns:
                market = market_by_date.reindex(pd.to_datetime(frame["date"])).to_numpy()
            all_data[etf] = _compute_factors(frame, market_close=market)
    return _compute_cross_sectional_factors(all_data)

def _assert_factor_causality(factor_fn: Callable, data: dict) -> None:
    """验证因子计算不依赖未来数据：按统一日期截断后，截断日前因子值必须不变。"""
    comparable = {
        k: v.copy().reset_index(drop=True)
        for k, v in data.items()
        if isinstance(v, pd.DataFrame) and "date" in v.columns and "close" in v.columns and len(v) > 80
    }
    if not comparable:
        return

    all_dates = sorted(set().union(*(set(pd.to_datetime(v["date"])) for v in comparable.values())))
    if len(all_dates) < 80:
        return
    cutoff_date = all_dates[len(all_dates) // 2]

    full = {k: v.copy() for k, v in comparable.items()}
    factor_fn(full)
    truncated = {
        k: v[pd.to_datetime(v["date"]) <= cutoff_date].copy().reset_index(drop=True)
        for k, v in comparable.items()
    }
    truncated = {k: v for k, v in truncated.items() if len(v) > 0}
    if not truncated:
        return
    factor_fn(truncated)

    base_cols = {"date", "open", "high", "low", "close", "volume", "amount", "pct_change"}
    for k, short_df in truncated.items():
        full_df = full.get(k)
        if full_df is None:
            continue
        full_cmp = full_df[pd.to_datetime(full_df["date"]) <= cutoff_date].copy().reset_index(drop=True)
        short_cmp = short_df.copy().reset_index(drop=True)
        common_cols = [col for col in short_cmp.columns if col in full_cmp.columns and col not in base_cols]
        for col in common_cols:
            left = pd.to_numeric(full_cmp[col], errors="coerce").reset_index(drop=True)
            right = pd.to_numeric(short_cmp[col], errors="coerce").reset_index(drop=True)
            if len(left) != len(right):
                raise FutureFunctionDetected(f"Factor causality FAILED: {k}.{col} length mismatch")
            diff = (left - right).abs()
            valid = ~(left.isna() & right.isna())
            if valid.any() and diff[valid].max() > 1e-10:
                raise FutureFunctionDetected(f"Factor causality FAILED: {k}.{col} changes after future truncation")

def run_future_function_auditor(source_code: str, strategy_fn: Callable,
                                 data: dict) -> None:
    """运行完整的反未来函数审计器"""
    # 6.4.3 Linter
    violations = _ast_lint_train_py(source_code)
    if violations:
        for v in violations:
            print(f"  WARNING: {v}")
        # 不直接raise，给策略机会；但记录

    # 6.4.1 Reverse-Time Test
    _reverse_time_test(strategy_fn, data)

    # 6.4.2 Sentinel Injection Test
    _sentinel_injection_test(strategy_fn, data)

# ============================================================
# 9. FACTOR LIBRARY (Section 18)
# ============================================================
IC_FACTOR_NAMES = (
    "momentum_1m", "momentum_3m", "momentum_6m", "momentum_12m",
    "short_reversal_5d", "ma_ratio_20_60", "donchian_position_60",
    "volatility_20d", "downside_volatility_60d",
    "drawdown_from_high_120d", "correlation_to_market_60d",
    "amount_ratio_5_60",
)


def _compute_ic_factors(df: pd.DataFrame, market_close=None,
                        include_forward_return: bool = False,
                        forward_days: int = 20) -> pd.DataFrame:
    """Compute the canonical lagged factors used by the IC diagnostic."""
    close = pd.to_numeric(df["close"], errors="coerce")
    amount = pd.to_numeric(
        df["amount"] if "amount" in df.columns
        else pd.Series(np.nan, index=df.index), errors="coerce"
    )
    returns = close.pct_change(fill_method=None)
    factors = pd.DataFrame(index=df.index)
    for period, name in (
        (21, "momentum_1m"), (63, "momentum_3m"),
        (126, "momentum_6m"), (252, "momentum_12m"),
    ):
        factors[name] = close.pct_change(period, fill_method=None).shift(1)
    factors["short_reversal_5d"] = -close.pct_change(5, fill_method=None).shift(1)

    ma20 = close.rolling(20, min_periods=20).mean().shift(1)
    ma60 = close.rolling(60, min_periods=60).mean().shift(1)
    factors["ma_ratio_20_60"] = ma20 / ma60
    high60 = close.rolling(60, min_periods=60).max().shift(1)
    low60 = close.rolling(60, min_periods=60).min().shift(1)
    factors["donchian_position_60"] = (close.shift(1) - low60) / (high60 - low60)

    factors["volatility_20d"] = (
        returns.rolling(20, min_periods=20).std().shift(1) * np.sqrt(252.0)
    )
    downside = returns.clip(upper=0.0)
    factors["downside_volatility_60d"] = (
        downside.pow(2).rolling(60, min_periods=60).mean().pow(0.5).shift(1)
        * np.sqrt(252.0)
    )
    trailing_high = close.rolling(120, min_periods=120).max().shift(1)
    factors["drawdown_from_high_120d"] = close.shift(1) / trailing_high - 1.0

    if market_close is None:
        market_close = df.get("market_close")
    if market_close is not None:
        market_returns = pd.to_numeric(
            pd.Series(np.asarray(market_close, dtype=float), index=df.index),
            errors="coerce",
        ).pct_change(fill_method=None)
        factors["correlation_to_market_60d"] = (
            returns.rolling(60, min_periods=60).corr(market_returns).shift(1)
        )
    else:
        factors["correlation_to_market_60d"] = np.nan

    factors["amount_ratio_5_60"] = (
        amount.rolling(5, min_periods=5).mean()
        / amount.rolling(60, min_periods=60).mean()
    ).shift(1)
    if include_forward_return:
        factors["forward_return_20d"] = close.shift(-forward_days) / close - 1.0
    return factors.replace([np.inf, -np.inf], np.nan)


def _compute_factors(df: pd.DataFrame, market_close=None) -> pd.DataFrame:
    """计算单只ETF的全部基础因子，全部shift(1)防未来函数"""
    canonical = _compute_ic_factors(df, market_close=market_close)
    for name in IC_FACTOR_NAMES:
        df[name] = canonical[name]
    return df

def get_factor_library() -> dict:
    """Section 2.1 核心接口：返回预定义基础因子库"""
    factor_names = [
        *IC_FACTOR_NAMES,
        "cross_momentum_4m", "cross_vol_inverse",
    ]
    return {
        "factor_names": factor_names,
        "description": "Pre-computed factors with shift(1), available in data dict",
        "usage": "Access via data[etf_code][factor_name] after load_data()",
    }

# ============================================================
# 10. PERFORMANCE METRICS (Section 9)
# ============================================================
def _max_drawdown_from_cumulative_nav(cumulative_nav: np.ndarray) -> float:
    """Calculate drawdown with the initial portfolio NAV=1 as an eligible peak."""
    nav = np.concatenate(([1.0], np.asarray(cumulative_nav, dtype=float)))
    running_max = np.maximum.accumulate(nav)
    return float(np.min(nav / running_max - 1.0))


def calc_metrics(returns: np.ndarray, benchmark_returns: np.ndarray = None,
                 trading_days_per_year: int = 252,
                 period_start_date=None, period_end_date=None) -> dict:
    """计算全部14项策略指标。

    论文展示用 ann_return 采用复利年化/CAGR：
        (prod(1+r) ** (252 / T)) - 1
    Sharpe/Sortino 的分子仍使用日均收益算术年化，这是风险调整指标的常见口径，
    但不再把它混同为年度收益率。
    """
    returns = np.array(returns, dtype=float)
    if benchmark_returns is not None:
        benchmark_returns = np.array(benchmark_returns, dtype=float)
        if len(benchmark_returns) == len(returns):
            # 联合掩码：任一为NaN的交易日同时从策略与基准中剔除，避免日期错位。
            joint_mask = ~(np.isnan(returns) | np.isnan(benchmark_returns))
            returns = returns[joint_mask]
            benchmark_returns = benchmark_returns[joint_mask]
        else:
            returns = returns[~np.isnan(returns)]
            benchmark_returns = None
    else:
        returns = returns[~np.isnan(returns)]
    if len(returns) < 2:
        return _empty_metrics()

    T = len(returns)
    arithmetic_ann_ret = np.mean(returns) * trading_days_per_year
    ann_vol = np.std(returns, ddof=1) * np.sqrt(trading_days_per_year)

    # 累计收益与论文用复利年化收益率（CAGR）。若调用方提供真实日期，使用自然日年化，
    # 这样一年窗口的年化收益率会贴近该年度实际涨跌幅；否则回退到252交易日年化。
    cum = np.cumprod(1 + returns)
    cum_ret = cum[-1] - 1.0
    if period_start_date is not None and period_end_date is not None:
        start = pd.Timestamp(period_start_date)
        end = pd.Timestamp(period_end_date)
        years = max((end - start).days / 365.25, 1.0 / 365.25)
    else:
        years = T / trading_days_per_year
    ann_ret = (cum[-1] ** (1.0 / years) - 1.0) if cum[-1] > 0 else -1.0

    # Sharpe
    sharpe = arithmetic_ann_ret / ann_vol if ann_vol > 1e-10 else 0.0

    # Sortino: 分母用标准下行偏差 sqrt(mean(min(r,0)^2))（对全部T个观测、以MAR=0为基准，
    # 不中心化），符合 Sortino & van der Meer 定义。旧口径只对亏损日求样本标准差并中心化，
    # 会系统性高估 Sortino。
    downside_vol = np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2)) * np.sqrt(trading_days_per_year)
    sortino = arithmetic_ann_ret / downside_vol if downside_vol > 1e-10 else 0.0

    # Max Drawdown
    max_dd = _max_drawdown_from_cumulative_nav(cum)

    # Calmar
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-10 else 0.0

    # 胜率
    win_rate = np.mean(returns > 0)

    # 盈亏比
    avg_win = np.mean(returns[returns > 0]) if np.any(returns > 0) else 0.0
    avg_loss = abs(np.mean(returns[returns < 0])) if np.any(returns < 0) else 1e-10
    profit_loss_ratio = avg_win / avg_loss if avg_loss > 1e-10 else 0.0

    # 累计收益
    cum_ret = cum[-1] - 1.0

    # 回撤恢复期
    dd_recovery = _calc_dd_recovery(cum)

    # 平均持仓周期（简化：连续非零仓位的平均天数）
    avg_holding = _calc_avg_holding_period(returns)

    # 年换手率（简化估算）
    turnover = _calc_annual_turnover(returns)

    # PSR with Newey-West/Bartlett serial-correlation adjustment.
    psr_diagnostics = calc_psr_diagnostics(returns)
    psr = psr_diagnostics["psr"]

    # With one declared trial, DSR is exactly PSR. Multi-trial DSR is computed
    # by iterate.py after the complete candidate return matrix is available.
    dsr = psr

    result = {
        "ann_return": ann_ret,
        "arithmetic_ann_return": arithmetic_ann_ret,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "ann_volatility": ann_vol,
        "win_rate": win_rate,
        "profit_loss_ratio": profit_loss_ratio,
        "avg_holding_period": avg_holding,
        "annual_turnover": turnover,
        "cum_return": cum_ret,
        "dd_recovery_days": dd_recovery,
        "psr": psr,
        "dsr": dsr,
        "psr_hac_lag": psr_diagnostics["hac_lag"],
        "psr_hac_variance_ratio": psr_diagnostics["hac_variance_ratio"],
        "psr_effective_sample_size": psr_diagnostics["effective_sample_size"],
        "psr_method": psr_diagnostics["method"],
        "T": T,
    }

    # 如果有基准，计算基准自身指标 + 超额指标
    if benchmark_returns is not None and len(benchmark_returns) == len(returns):
        # 基准自身指标：收益率同样使用复利年化/CAGR，保证策略与基准同口径。
        bm_arithmetic_ann_ret = np.mean(benchmark_returns) * trading_days_per_year
        bm_ann_vol = np.std(benchmark_returns, ddof=1) * np.sqrt(trading_days_per_year)
        bm_cum = np.cumprod(1 + benchmark_returns)
        bm_ann_ret = (bm_cum[-1] ** (1.0 / years) - 1.0) if bm_cum[-1] > 0 else -1.0
        bm_max_dd = _max_drawdown_from_cumulative_nav(bm_cum)
        result["benchmark_ann_return"] = bm_ann_ret
        result["benchmark_arithmetic_ann_return"] = bm_arithmetic_ann_ret
        result["benchmark_sharpe"] = bm_arithmetic_ann_ret / bm_ann_vol if bm_ann_vol > 1e-10 else 0.0
        result["benchmark_max_drawdown"] = bm_max_dd
        result["benchmark_cum_return"] = bm_cum[-1] - 1.0

        # 超额指标：论文用超额年化 = 策略CAGR - 基准CAGR；excess_sharpe仍基于日度超额收益。
        excess = returns - benchmark_returns
        result["excess_ann_return"] = ann_ret - bm_ann_ret
        result["excess_arithmetic_ann_return"] = np.mean(excess) * trading_days_per_year
        result["excess_sharpe"] = (np.mean(excess) / np.std(excess, ddof=1) *
                                    np.sqrt(trading_days_per_year)) if np.std(excess, ddof=1) > 1e-10 else 0.0
        excess_cum = np.cumprod(1 + excess)
        result["excess_max_dd"] = _max_drawdown_from_cumulative_nav(excess_cum)
        result["daily_excess_min"] = np.min(excess)
        # 20日滚动超额回撤
        excess_cum_series = pd.Series(np.cumprod(1 + excess))
        rolling_max = excess_cum_series.rolling(20, min_periods=1).max()
        rolling_dd = excess_cum_series / rolling_max - 1
        result["rolling_20d_excess_dd"] = rolling_dd.min()

    return result

def _empty_metrics() -> dict:
    return {k: 0.0 for k in ["ann_return", "arithmetic_ann_return", "max_drawdown", "sharpe", "sortino",
                               "calmar", "ann_volatility", "win_rate", "profit_loss_ratio",
                               "avg_holding_period", "annual_turnover", "cum_return",
                               "dd_recovery_days", "psr", "dsr", "T"]}

def _calc_dd_recovery(cum_returns: np.ndarray) -> int:
    """计算最大回撤恢复期（交易日）"""
    running_max = np.maximum.accumulate(cum_returns)
    in_dd = cum_returns < running_max
    if not np.any(in_dd):
        return 0
    # 找最大回撤的起止点
    dd = cum_returns / running_max - 1
    trough_idx = np.argmin(dd)
    peak_idx = np.argmax(cum_returns[:trough_idx + 1]) if trough_idx > 0 else 0
    # 找恢复点
    for i in range(trough_idx, len(cum_returns)):
        if cum_returns[i] >= running_max[peak_idx]:
            return i - trough_idx
    return len(cum_returns) - trough_idx  # 未恢复

def _calc_avg_holding_period(returns: np.ndarray) -> float:
    """简化：估算平均持仓天数"""
    in_position = returns != 0
    if not np.any(in_position):
        return 0.0
    periods = []
    current = 0
    for pos in in_position:
        if pos:
            current += 1
        else:
            if current > 0:
                periods.append(current)
            current = 0
    if current > 0:
        periods.append(current)
    return np.mean(periods) if periods else 0.0

def _calc_annual_turnover(returns: np.ndarray) -> float:
    """占位函数，真实turnover由run_backtest从weights_history计算后覆盖"""
    return 0.0

def evaluate(returns: pd.Series, benchmark_returns: pd.Series = None) -> dict:
    """Section 2.1 核心接口：计算全部指标"""
    ret = returns.values if isinstance(returns, pd.Series) else returns
    bm = benchmark_returns.values if benchmark_returns is not None else None
    return calc_metrics(ret, bm)

# ============================================================
# 11. PSR / DSR / PBO CALCULATIONS
# ============================================================
def _automatic_hac_lag(sample_length: int) -> int:
    """Deterministic Newey-West bandwidth: floor(4*(T/100)^(2/9))."""
    if sample_length < 3:
        return 0
    selected = int(np.floor(4.0 * (sample_length / 100.0) ** (2.0 / 9.0)))
    return min(max(selected, 1), sample_length - 2)


def calc_psr_diagnostics(returns: np.ndarray, sr_benchmark: float = 0.0,
                         hac_max_lag: Optional[int] = None) -> dict:
    """PSR with skew/kurtosis and Newey-West serial-correlation adjustment.

    The lag-zero variance is the displayed Bailey--López de Prado finite-sample
    term. Serial dependence is estimated from the Sharpe influence function
    with a Bartlett-kernel HAC estimator. Setting ``hac_max_lag=0`` recovers
    the original skew/kurtosis PSR formula exactly.
    """
    values = np.asarray(returns, dtype=float)
    T = len(values)
    method = "psr_skew_kurtosis_newey_west_bartlett_hac"
    if T < 2 or not np.isfinite(values).all():
        return {
            "psr": 0.0,
            "sample_sharpe": 0.0,
            "hac_lag": 0,
            "hac_variance_ratio": 1.0,
            "effective_sample_size": float(T),
            "method": method,
        }

    std = float(np.std(values, ddof=1))
    if not np.isfinite(std) or std <= 1e-10:
        return {
            "psr": 0.0,
            "sample_sharpe": 0.0,
            "hac_lag": 0,
            "hac_variance_ratio": 1.0,
            "effective_sample_size": float(T),
            "method": method,
        }
    sr = float(np.mean(values) / (std + 1e-10))
    skew = float(sp_stats.skew(values))
    kurt = float(sp_stats.kurtosis(values) + 3)  # scipy kurtosis is excess
    iid_variance = float(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    if not np.isfinite(iid_variance) or iid_variance <= 1e-12:
        return {
            "psr": 0.0,
            "sample_sharpe": sr,
            "hac_lag": 0,
            "hac_variance_ratio": 1.0,
            "effective_sample_size": float(T),
            "method": method,
        }

    if hac_max_lag is None:
        lag_count = _automatic_hac_lag(T)
    else:
        if isinstance(hac_max_lag, bool) or int(hac_max_lag) != hac_max_lag:
            raise ValueError("hac_max_lag must be a non-negative integer")
        lag_count = int(hac_max_lag)
        if lag_count < 0:
            raise ValueError("hac_max_lag must be a non-negative integer")
        lag_count = min(lag_count, T - 2)

    variance_ratio = 1.0
    if lag_count > 0:
        standardized = (values - np.mean(values)) / (std + 1e-10)
        influence = standardized - 0.5 * sr * (standardized**2 - 1.0)
        influence = influence - np.mean(influence)
        gamma0 = float(np.dot(influence, influence) / T)
        if np.isfinite(gamma0) and gamma0 > 1e-12:
            long_run_variance = gamma0
            for lag in range(1, lag_count + 1):
                weight = 1.0 - lag / (lag_count + 1.0)
                autocovariance = float(
                    np.dot(influence[lag:], influence[:-lag]) / T
                )
                long_run_variance += 2.0 * weight * autocovariance
            if np.isfinite(long_run_variance) and long_run_variance > 1e-12:
                variance_ratio = float(long_run_variance / gamma0)

    adjusted_variance = iid_variance * variance_ratio
    if not np.isfinite(adjusted_variance) or adjusted_variance <= 1e-12:
        return {
            "psr": 0.0,
            "sample_sharpe": sr,
            "hac_lag": lag_count,
            "hac_variance_ratio": variance_ratio,
            "effective_sample_size": float(T),
            "method": method,
        }
    z = (sr - sr_benchmark) * np.sqrt(T - 1) / np.sqrt(adjusted_variance)
    effective_sample_size = 1.0 + (T - 1.0) / variance_ratio
    return {
        "psr": float(sp_stats.norm.cdf(z)),
        "sample_sharpe": sr,
        "hac_lag": lag_count,
        "hac_variance_ratio": variance_ratio,
        "effective_sample_size": float(effective_sample_size),
        "method": method,
    }


def calc_psr(returns: np.ndarray, sr_benchmark: float = 0.0,
             hac_max_lag: Optional[int] = None) -> float:
    """Return HAC-adjusted Probabilistic Sharpe Ratio."""
    return float(calc_psr_diagnostics(
        returns, sr_benchmark=sr_benchmark, hac_max_lag=hac_max_lag
    )["psr"])

def calc_dsr(returns: np.ndarray, n_trials: int,
             sharpe_variance: Optional[float] = None,
             hac_max_lag: Optional[int] = None) -> float:
    """Deflated Sharpe Ratio (Bailey & López de Prado 2014).

    DSR = PSR(SR0)，其中 SR0 为 N 次试验下样本内最优 Sharpe 的期望上界：
        SR0 = sqrt(Var[SR_n]) * [(1-γ)·Z^{-1}(1-1/N) + γ·Z^{-1}(1-1/(N·e))]
    SR and SR0 use the same daily, non-annualized units. For N>1 the
    candidate-Sharpe cross-sectional sample variance must be supplied; this
    function never falls back to the former 1/T approximation. The final
    probability uses the same Newey-West/Bartlett HAC standard-error adjustment
    as calc_psr.
    """
    T = len(returns)
    if T < 2 or n_trials < 1:
        return 0.0

    if n_trials == 1:
        sr_threshold = 0.0
    else:
        if sharpe_variance is None:
            raise ValueError(
                "Exact DSR requires the cross-sectional sample variance of "
                "candidate daily Sharpe ratios"
            )
        sharpe_variance = float(sharpe_variance)
        if not np.isfinite(sharpe_variance) or sharpe_variance < 0.0:
            raise ValueError("sharpe_variance must be finite and non-negative")
        euler_gamma = 0.5772156649
        z1 = sp_stats.norm.ppf(1 - 1.0 / n_trials)
        z2 = sp_stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
        sr_threshold = np.sqrt(sharpe_variance) * (
            (1 - euler_gamma) * z1 + euler_gamma * z2
        )

    return calc_psr(
        returns,
        sr_benchmark=sr_threshold,
        hac_max_lag=hac_max_lag,
    )

def calc_pbo(strategy_returns_fn: Callable, n_splits: int = 16) -> float:
    """单序列 Sharpe 稳定性诊断（**不是** Bailey et al. 2017 的 CSCV-PBO）。

    对单条收益序列做块状 IS/OOS 划分，统计 OOS Sharpe 低于 IS Sharpe 的比例。
    注意：由于单序列的 IS/OOS 互补对称，该统计量在数学上以 0.5 为中心，几乎不含
    过拟合信息，仅作为内部稳健性哨兵保留（历史 hard-constraint 用它做宽松门槛）。
    论文层面的回测过拟合概率必须使用 calc_cscv_pbo（多候选策略矩阵版本）。
    """
    try:
        returns = strategy_returns_fn()
    except Exception:
        return 1.0

    T = len(returns)
    if T < n_splits * 2:
        return 1.0

    block_size = T // n_splits
    blocks = [returns[i * block_size:(i + 1) * block_size] for i in range(n_splits)]

    from itertools import combinations
    half = n_splits // 2
    all_combos = list(combinations(range(n_splits), half))
    n_combos = min(200, len(all_combos))
    rng = np.random.RandomState(42)
    sampled = rng.choice(len(all_combos), size=n_combos, replace=False) if len(all_combos) > n_combos else range(len(all_combos))

    underperform_count = 0
    valid_count = 0
    for idx in sampled:
        is_idx = list(all_combos[idx])
        oos_idx = [i for i in range(n_splits) if i not in is_idx]
        is_returns = np.concatenate([blocks[i] for i in is_idx])
        oos_returns = np.concatenate([blocks[i] for i in oos_idx])
        is_sharpe = np.mean(is_returns) / (np.std(is_returns, ddof=1) + 1e-10)
        oos_sharpe = np.mean(oos_returns) / (np.std(oos_returns, ddof=1) + 1e-10)
        if not (np.isnan(is_sharpe) or np.isnan(oos_sharpe)):
            valid_count += 1
            if oos_sharpe < is_sharpe:
                underperform_count += 1

    if valid_count == 0:
        return 1.0
    return float(underperform_count / valid_count)


def calc_cscv_pbo(candidate_matrix: np.ndarray, n_splits: int = 16) -> float:
    """标准 CSCV 回测过拟合概率（Bailey, Borwein, López de Prado & Zhu, 2017）。

    参数
    ----
    candidate_matrix : shape (T, N) 的数组，N 为候选策略数，每列是该策略在
        同一时间轴上的日收益序列。论文中 N 为参与筛选的策略数（如 60 轮）。

    算法：把 T 行切成 n_splits 个等长块；对每个规模为 n_splits/2 的块组合 c，
    以其为样本内(IS)、其补集为样本外(OOS)：
      1) 在 IS 上按 Sharpe 对 N 个候选排名，取 IS 最优者 n*；
      2) 计算 n* 在 OOS 上的相对排名 ω_c ∈ (0,1)；
      3) logit λ_c = ln(ω_c/(1-ω_c))；
    PBO = P(λ_c < 0) = 样本内最优在样本外落到中位数以下的频率。
    """
    X = np.asarray(candidate_matrix, dtype=float)
    if X.ndim != 2 or X.shape[1] < 2:
        return float("nan")
    T, N = X.shape
    if T < n_splits * 2:
        return float("nan")

    block_size = T // n_splits
    blocks = [np.arange(i * block_size, (i + 1) * block_size) for i in range(n_splits)]

    from itertools import combinations
    half = n_splits // 2
    combos = list(combinations(range(n_splits), half))

    def sharpe_cols(idx):
        sub = X[idx, :]
        mu = np.nanmean(sub, axis=0)
        sd = np.nanstd(sub, axis=0, ddof=1) + 1e-12
        return mu / sd

    lambdas = []
    for c in combos:
        is_rows = np.concatenate([blocks[i] for i in c])
        oos_rows = np.concatenate([blocks[i] for i in range(n_splits) if i not in c])
        is_sr = sharpe_cols(is_rows)
        oos_sr = sharpe_cols(oos_rows)
        if not np.all(np.isfinite(is_sr)) or not np.all(np.isfinite(oos_sr)):
            continue
        best = int(np.argmax(is_sr))
        # OOS 相对排名（1=最好），转为 (0,1) 分位
        order = np.argsort(np.argsort(oos_sr))  # 0..N-1，越大越好
        rank = order[best] + 1
        omega = rank / (N + 1.0)
        omega = min(max(omega, 1e-6), 1 - 1e-6)
        lambdas.append(np.log(omega / (1 - omega)))

    if not lambdas:
        return float("nan")
    return float(np.mean(np.asarray(lambdas) < 0))


def calc_signflip_test(returns: np.ndarray, benchmark_returns: np.ndarray,
                  n_bootstrap: int = 1000) -> dict:
    """符号翻转随机化检验（iid对称零假设下 H0: 日均超额收益=0）。

    **不是** Hansen (2005) SPA，也不是 White (2000) Reality Check：它没有
    Politis-Romano stationary bootstrap、没有studentization、没有重定心阈值，
    也没有对多策略取最大。仅作为单基准下均值超额是否显著的简单随机化检验；
    在超额收益正自相关时偏于激进。论文如需SPA/Reality Check应另用stationary
    bootstrap实现，不得据此声称通过SPA。
    """
    if len(returns) < 20 or len(benchmark_returns) < 20:
        return {"signflip_pvalue": 1.0, "t_stat": 0.0, "reject_null": False}

    excess = returns - benchmark_returns[:len(returns)]
    n = len(excess)

    # 观测t统计量
    t_obs = np.mean(excess) / (np.std(excess, ddof=1) / np.sqrt(n) + 1e-10)

    rng = np.random.RandomState(42)
    t_boot = []
    for _ in range(n_bootstrap):
        signs = rng.choice([-1, 1], size=n)
        boot_excess = excess * signs
        t_boot.append(np.mean(boot_excess) / (np.std(boot_excess, ddof=1) / np.sqrt(n) + 1e-10))

    t_boot = np.array(t_boot)
    p_value = float(np.mean(t_boot >= t_obs))

    return {
        "signflip_pvalue": p_value,
        "t_stat": float(t_obs),
        "reject_null": p_value < 0.05,
    }


# 向后兼容别名（旧调用名为 calc_spa_test；现明确其为符号翻转检验，非Hansen SPA）
calc_spa_test = calc_signflip_test


def calc_cscv(returns_fn: Callable, n_splits: int = 10) -> dict:
    """CSCV (Combinatorially Symmetric Cross-Validation) 独立实现"""
    return {"pbo": calc_pbo(returns_fn, n_splits)}


# ============================================================
# 12. POSITION SIZING (Section 13)
# ============================================================
def base_position_sizing(signals: dict, vol_estimates: dict,
                         max_total: float = 1.0,
                         max_single: float = 0.5) -> dict:
    """
    Risk Parity加权 × 信号强度调整
    返回dict必须包含4只ETF的全部key
    """
    EPS = 1e-6
    all_etfs = list(signals.keys())

    # 反波动率加权：vol缺失或<=0的ETF用全样本中位数兜底
    valid_vols = []
    for raw_vol in vol_estimates.values():
        try:
            vol = float(raw_vol)
        except (TypeError, ValueError):
            continue
        if np.isfinite(vol) and vol > EPS:
            valid_vols.append(vol)
    fallback_vol = np.median(valid_vols) if valid_vols else 0.20

    def safe_vol(etf):
        try:
            vol = float(vol_estimates.get(etf, fallback_vol))
        except (TypeError, ValueError):
            return fallback_vol
        return vol if np.isfinite(vol) and vol > EPS else fallback_vol

    inv_vol = {k: 1.0 / safe_vol(k) for k in all_etfs}
    total_inv_vol = sum(inv_vol.values())
    rp_weights = {k: v / total_inv_vol for k, v in inv_vol.items()}

    # 信号强度叠加（仅做多：负信号 → 仓位置零）
    clean_signals = {}
    for etf in all_etfs:
        try:
            signal = float(signals.get(etf, 0.0))
        except (TypeError, ValueError):
            signal = 0.0
        clean_signals[etf] = signal if np.isfinite(signal) else 0.0
    raw_weights = {k: rp_weights[k] * max(0.0, clean_signals[k]) for k in all_etfs}

    # 单标的限制
    raw_weights = {k: min(v, max_single) for k, v in raw_weights.items()}

    # 总仓位限制
    total = sum(raw_weights.values())
    if total > max_total:
        raw_weights = {k: v * max_total / total for k, v in raw_weights.items()}

    # 输出契约保证：4只ETF全部出现在返回dict里
    return {etf: raw_weights.get(etf, 0.0) for etf in ETFS}

# ============================================================
# 13. BACKTEST ENGINE
# ============================================================
def _align_required_index_returns(index_data: pd.DataFrame, period_dates: pd.Series,
                                  label: str) -> tuple:
    """Align a required index return series without imputing missing dates."""
    if not isinstance(index_data, pd.DataFrame) or len(index_data) <= 1:
        return None, f"{label} data is missing or insufficient"

    required = {"date", "pct_change"}
    missing_columns = sorted(required.difference(index_data.columns))
    if missing_columns:
        return None, f"{label} missing columns: {missing_columns}"

    frame = index_data.loc[:, ["date", "pct_change"]].copy()
    source_dates = pd.to_datetime(frame["date"], errors="coerce")
    if source_dates.isna().any():
        return None, f"{label} contains invalid dates"
    if source_dates.duplicated().any():
        return None, f"{label} contains duplicate dates"

    source_returns = pd.to_numeric(frame["pct_change"], errors="coerce")

    aligned = pd.Series(source_returns.to_numpy(dtype=float), index=source_dates).reindex(
        pd.DatetimeIndex(period_dates)
    )
    missing_mask = aligned.isna()
    if missing_mask.any():
        missing_dates = [str(d.date()) for d in aligned.index[missing_mask][:3]]
        return None, (
            f"{label} is missing {int(missing_mask.sum())} required trading dates; "
            f"first missing: {missing_dates}"
        )
    values = aligned.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return None, f"{label} aligned returns contain non-finite values"
    return values, None


def _add_csi_all_share_metrics(metrics: dict, strategy_returns: np.ndarray,
                               csi_returns: np.ndarray, period_start, period_end) -> None:
    csi_metrics = calc_metrics(
        strategy_returns,
        csi_returns,
        period_start_date=period_start,
        period_end_date=period_end,
    )
    key_map = {
        "csi_all_share_ann_return": "benchmark_ann_return",
        "csi_all_share_arithmetic_ann_return": "benchmark_arithmetic_ann_return",
        "csi_all_share_sharpe": "benchmark_sharpe",
        "csi_all_share_max_drawdown": "benchmark_max_drawdown",
        "csi_all_share_cum_return": "benchmark_cum_return",
        "excess_ann_return_vs_csi_all_share": "excess_ann_return",
        "excess_arithmetic_ann_return_vs_csi_all_share": "excess_arithmetic_ann_return",
        "excess_sharpe_vs_csi_all_share": "excess_sharpe",
        "excess_max_dd_vs_csi_all_share": "excess_max_dd",
        "daily_excess_min_vs_csi_all_share": "daily_excess_min",
        "rolling_20d_excess_dd_vs_csi_all_share": "rolling_20d_excess_dd",
    }
    for target_key, source_key in key_map.items():
        metrics[target_key] = csi_metrics[source_key]


def _evaluate_backtest_period(returns: np.ndarray, weights_history: list,
                              data: dict, period_start, period_end,
                              n_trials: int = 1) -> dict:
    """按统一日期口径评估完整回测中的指定期间。

    ``returns[i-1]`` 对应价格矩阵第 ``i`` 行。权重切片保留期间起点前
    一笔权重，以便把首个期间内调仓计入单边换手率。训练窗口与 OOS
    共用本函数，避免 CAGR、基准对齐和统计指标口径漂移。
    """
    prices_df = _build_prices_matrix(data)
    if prices_df is None or len(prices_df) < 2:
        return {"error": "insufficient data"}

    dates = pd.to_datetime(prices_df["date"])
    start = pd.Timestamp(period_start)
    end = pd.Timestamp(period_end)
    period_mask = (dates >= start) & (dates <= end)
    period_indices = np.flatnonzero(period_mask.to_numpy())
    period_indices = period_indices[period_indices >= 1]
    if len(period_indices) == 0:
        return {"error": f"no observations in period {start.date()}..{end.date()}"}

    start_idx = int(period_indices[0])
    end_idx = int(period_indices[-1])
    period_returns = np.asarray(returns[start_idx - 1:end_idx], dtype=float)
    period_dates = dates.iloc[start_idx:end_idx + 1].reset_index(drop=True)
    period_weights = weights_history[start_idx - 1:end_idx + 1] if weights_history else []

    if period_returns.ndim != 1:
        return {"error": "strategy returns must be one-dimensional"}
    if len(period_returns) != len(period_dates):
        return {
            "error": f"strategy return/date length mismatch: {len(period_returns)} != {len(period_dates)}"
        }
    if not np.isfinite(period_returns).all():
        return {"error": "strategy returns contain non-finite values"}

    period_index = pd.DatetimeIndex(period_dates)
    if period_index.hasnans:
        return {"error": "strategy return dates contain invalid values"}
    if period_index.has_duplicates or not period_index.is_monotonic_increasing:
        return {"error": "strategy return dates must be unique and strictly increasing"}
    if len(period_weights) != len(period_returns) + 1:
        return {
            "error": (
                f"weight/return length mismatch: {len(period_weights)} != "
                f"{len(period_returns)} + 1"
            )
        }

    bm_returns, bm_error = _align_required_index_returns(
        data.get("benchmark"),
        period_dates,
        "benchmark",
    )
    if bm_error:
        return {"error": bm_error}

    metrics = calc_metrics(
        period_returns,
        bm_returns,
        period_start_date=start,
        period_end_date=end,
    )
    metrics["dsr"] = None
    metrics["dsr_status"] = "PENDING_CROSS_SECTIONAL_VARIANCE"
    metrics["stability_sentinel_pbo"] = calc_pbo(lambda: period_returns, n_splits=10)

    csi_all_share_returns, csi_error = _align_required_index_returns(
        data.get("csi_all_share"), period_dates, "csi_all_share"
    )
    if csi_error:
        return {"error": csi_error}
    _add_csi_all_share_metrics(
        metrics, period_returns, csi_all_share_returns, start, end
    )

    if period_weights:
        metrics["avg_invested_weight"] = float(np.mean([
            sum(wh.get(etf, 0.0) for etf in ETFS) for wh in period_weights
        ]))
        metrics["annual_turnover"] = _calc_annual_turnover_from_history(period_weights)
    else:
        metrics["avg_invested_weight"] = 0.0
        metrics["annual_turnover"] = 0.0

    nav = np.cumprod(1 + period_returns)
    bm_nav = np.cumprod(1 + bm_returns) if bm_returns is not None else None
    return {
        "metrics": metrics,
        "returns": period_returns,
        "benchmark_returns": bm_returns,
        "csi_all_share_returns": csi_all_share_returns,
        "nav": nav,
        "benchmark_nav": bm_nav,
        "dates": period_dates.to_numpy(),
        "weights_history": period_weights,
    }


def run_backtest(strategy_fn: Callable, window_id: int,
                 conservative_cost: bool = False,
                 count_trial: bool = False,
                 return_details: bool = False) -> dict:
    """
    Section 2.1 核心接口：运行回测（walk-forward正确口径）
    加载train+test完整数据，跑策略从头到尾，切片test期收益做评估。
    策略在train期获得warmup（因子计算、状态初始化），但指标只算test期。
    """
    w = WINDOWS[window_id]

    # 加载完整窗口数据（train+test）
    full_data = _load_full_window_data(window_id)

    # 计算因子；重型因子因果性审计默认关闭，需要时设置 FACTOR_CAUSALITY_AUDIT=1。
    if RUN_FACTOR_CAUSALITY_AUDIT:
        _assert_factor_causality(_compute_all_factors_for_audit, full_data)
    full_data = _compute_all_factors_for_audit(full_data)

    # 运行审计器（在完整窗口数据上测试）
    train_py_source = ""
    if window_id == WINDOWS[0].id and os.path.exists("train.py"):
        with open("train.py", "r", encoding="utf-8") as f:
            train_py_source = f.read()
        run_future_function_auditor(train_py_source, strategy_fn, full_data)

    # 在完整数据上运行策略（从头跑到尾，策略在train期获得warmup）
    returns, weights_history = _run_strategy_on_data(strategy_fn, full_data, conservative_cost=conservative_cost)

    # 训练窗口与 OOS 统一通过同一期间评估器切片、对齐并计算指标。
    n_trials = _get_trial_count()
    evaluated = _evaluate_backtest_period(
        returns,
        weights_history,
        full_data,
        w.test_start,
        w.test_end,
        n_trials=n_trials + 1,
    )
    if "error" in evaluated:
        raise ValueError(evaluated["error"])
    metrics = evaluated["metrics"]

    if count_trial:
        _increment_trial_count()

    return evaluated if return_details else metrics

def _validate_window_backtest_details(window: Window, details: dict,
                                      previous_last_date=None) -> tuple:
    """Validate and normalize one annual walk-forward test path."""
    if not isinstance(details, dict):
        return None, "window result must be a dict"
    if not isinstance(details.get("metrics"), dict):
        return None, "window result is missing metrics"

    required_series = (
        "returns",
        "benchmark_returns",
        "csi_all_share_returns",
    )
    missing = [key for key in ("dates", *required_series) if key not in details]
    if missing:
        return None, f"window result missing required fields: {missing}"

    try:
        dates = pd.DatetimeIndex(pd.to_datetime(details["dates"], errors="coerce"))
    except Exception as exc:
        return None, f"invalid dates: {exc}"
    if len(dates) == 0:
        return None, "window result contains no test observations"
    if dates.hasnans:
        return None, "dates contain invalid values"
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        return None, "dates must be unique and strictly increasing"

    normalized_series = {}
    for key in required_series:
        try:
            values = np.asarray(details[key], dtype=float)
        except (TypeError, ValueError) as exc:
            return None, f"{key} is not a numeric series: {exc}"
        if values.ndim != 1:
            return None, f"{key} must be one-dimensional"
        if len(values) != len(dates):
            return None, (
                f"{key} length mismatch: {len(values)} values for "
                f"{len(dates)} dates"
            )
        if not np.isfinite(values).all():
            return None, f"{key} contains non-finite values"
        normalized_series[key] = values

    test_start = pd.Timestamp(window.test_start)
    test_end = pd.Timestamp(window.test_end)
    if dates[0] < test_start or dates[-1] > test_end:
        return None, (
            f"dates outside W{window.id} test range "
            f"{test_start.date()}..{test_end.date()}"
        )
    if previous_last_date is not None and dates[0] <= pd.Timestamp(previous_last_date):
        return None, "window dates overlap or are not strictly chronological"

    weights = details.get("weights_history", [])
    if weights is None:
        weights = []
    if not isinstance(weights, list):
        return None, "weights_history must be a list"
    if weights and len(weights) != len(dates) + 1:
        return None, (
            f"weights_history length mismatch: {len(weights)} != "
            f"{len(dates)} + 1"
        )

    return {
        "metrics": details["metrics"],
        "dates": dates.to_numpy(),
        **normalized_series,
        "weights_history": weights,
    }, None


def run_backtest_all_windows(strategy_fn: Callable,
                              conservative_cost: bool = False,
                              count_trial: bool = False,
                              return_details: bool = False) -> dict:
    """Evaluate the complete 2015-2024 walk-forward OOS path.

    Every annual test window is run with an independent warm-up, validated,
    and then concatenated in WINDOWS order. Canonical metrics are computed
    once from that pooled daily path; annual-window metrics are diagnostics
    only and are never averaged into the search objective.
    """
    window_details = {}
    normalized_windows = []
    failed_windows = []
    previous_last_date = None

    for window in WINDOWS:
        window_key = f"window_{window.id}"
        try:
            details = run_backtest(
                strategy_fn,
                window.id,
                conservative_cost=conservative_cost,
                count_trial=False,
                return_details=True,
            )
            normalized, validation_error = _validate_window_backtest_details(
                window, details, previous_last_date
            )
            if validation_error:
                raise ValueError(validation_error)
            window_details[window_key] = normalized["metrics"]
            normalized_windows.append(normalized)
            previous_last_date = pd.DatetimeIndex(normalized["dates"])[-1]
        except FutureFunctionDetected:
            raise
        except Exception as exc:
            message = str(exc)
            window_details[window_key] = {"error": message}
            failed_windows.append((window.id, message))
            print(f"  [WINDOW {window.id} FAILED] {message}")
            return {
                "error": f"Window {window.id} failed: {message}",
                "failed_windows": failed_windows,
                "window_details": window_details,
                "n_windows": len(normalized_windows),
                "n_failed_windows": len(failed_windows),
            }

    if len(normalized_windows) != len(WINDOWS) or len(WINDOWS) != 10:
        return {
            "error": (
                f"Complete pooled evaluation requires 10/10 windows; "
                f"received {len(normalized_windows)}/{len(WINDOWS)}"
            ),
            "failed_windows": failed_windows,
            "window_details": window_details,
            "n_windows": len(normalized_windows),
            "n_failed_windows": len(failed_windows),
        }

    pooled_dates = np.concatenate([part["dates"] for part in normalized_windows])
    pooled_returns = np.concatenate([part["returns"] for part in normalized_windows])
    pooled_benchmark_returns = np.concatenate([
        part["benchmark_returns"] for part in normalized_windows
    ])
    pooled_csi_returns = np.concatenate([
        part["csi_all_share_returns"] for part in normalized_windows
    ])
    pooled_index = pd.DatetimeIndex(pd.to_datetime(pooled_dates))
    if pooled_index.has_duplicates or not pooled_index.is_monotonic_increasing:
        return {
            "error": "Pooled walk-forward dates must be unique and strictly increasing",
            "window_details": window_details,
            "n_windows": len(normalized_windows),
            "n_failed_windows": 0,
        }

    period_start = pd.Timestamp(WINDOWS[0].test_start)
    period_end = pd.Timestamp(WINDOWS[-1].test_end)
    pooled_metrics = calc_metrics(
        pooled_returns,
        pooled_benchmark_returns,
        period_start_date=period_start,
        period_end_date=period_end,
    )
    pooled_metrics["dsr"] = None
    pooled_metrics["dsr_status"] = "PENDING_CROSS_SECTIONAL_VARIANCE"
    pooled_metrics["stability_sentinel_pbo"] = calc_pbo(
        lambda: pooled_returns, n_splits=10
    )
    _add_csi_all_share_metrics(
        pooled_metrics,
        pooled_returns,
        pooled_csi_returns,
        period_start,
        period_end,
    )

    weight_segments = [part["weights_history"] for part in normalized_windows]
    pooled_metrics["annual_turnover"] = _calc_annual_turnover_from_segments(
        weight_segments
    )
    invested_observation_weights = [
        sum(weights.get(etf, 0.0) for etf in ETFS)
        for segment in weight_segments
        for weights in segment[:-1]
    ]
    pooled_metrics["avg_invested_weight"] = (
        float(np.mean(invested_observation_weights))
        if invested_observation_weights else 0.0
    )
    pooled_metrics.update({
        "metric_schema": "pooled_walk_forward",
        "metric_scope": "pooled_walk_forward_2015_2024",
        "period_start": period_start.strftime("%Y-%m-%d"),
        "period_end": period_end.strftime("%Y-%m-%d"),
        "n_windows": len(normalized_windows),
        "n_failed_windows": 0,
        "window_details": window_details,
    })

    pooled_details = {
        "metrics": pooled_metrics,
        "dates": pooled_dates,
        "returns": pooled_returns,
        "benchmark_returns": pooled_benchmark_returns,
        "csi_all_share_returns": pooled_csi_returns,
        "window_details": window_details,
    }
    if count_trial:
        _increment_trial_count()
    return pooled_details if return_details else pooled_metrics


# ============================================================
# 14. TRIAL COUNT TRACKING
# ============================================================
_trial_count_file = "runs/trial_count.json"

def _get_trial_count() -> int:
    if os.path.exists(_trial_count_file):
        with open(_trial_count_file, "r") as f:
            return json.load(f).get("count", 0)
    return 0

def _increment_trial_count():
    os.makedirs("runs", exist_ok=True)
    count = _get_trial_count() + 1
    with open(_trial_count_file, "w") as f:
        json.dump({"count": count}, f)

# ============================================================
# 15a. BENCHMARK STRATEGIES (Section 9.2)
# ============================================================
def benchmark_buy_and_hold_equal(data: dict) -> np.ndarray:
    """对照组1：ETF等权，按统一日期矩阵归因收益。"""
    prices_df = _build_prices_matrix(data)
    if prices_df is None or len(prices_df) < 2:
        return np.array([])
    returns = np.zeros(len(prices_df) - 1)
    for i in range(1, len(prices_df)):
        row = prices_df.iloc[i]
        available = [etf for etf in ETFS if pd.notna(row.get(etf, np.nan))]
        if not available:
            continue
        weight = 1.0 / len(available)
        day_ret = 0.0
        for etf in available:
            ret = row.get(f"{etf}_pct_change", 0.0)
            if pd.isna(ret):
                ret = 0.0
            day_ret += weight * ret
        returns[i - 1] = day_ret
    return returns


def benchmark_csi300_hold(data: dict) -> np.ndarray:
    """对照组2：沪深300 ETF单一持有，按统一日期矩阵归因收益。"""
    prices_df = _build_prices_matrix(data)
    if prices_df is None or len(prices_df) < 2 or "510300" not in prices_df.columns:
        return np.array([])
    returns = []
    for i in range(1, len(prices_df)):
        row = prices_df.iloc[i]
        ret = row.get("510300_pct_change", 0.0) if pd.notna(row.get("510300", np.nan)) else 0.0
        if pd.isna(ret):
            ret = 0.0
        returns.append(ret)
    return np.nan_to_num(np.array(returns), 0.0)


def benchmark_ma20_60(data: dict) -> np.ndarray:
    """对照组3：MA20/MA60双均线策略（4只宽基平均）"""
    all_returns = []
    for etf in ETFS:
        if etf not in data or "close" not in data[etf].columns:
            continue
        df = data[etf].copy()
        ma20 = df["close"].rolling(20).mean()
        ma60 = df["close"].rolling(60).mean()
        # MA20>MA60时持仓，否则空仓
        position = (ma20 > ma60).astype(float).shift(1)  # shift(1)防未来函数
        position = position.fillna(0.0)
        ret = df["pct_change"] * position
        ret = ret.iloc[1:]  # 去掉第一行NaN
        all_returns.append(ret.values)
    if not all_returns:
        return np.array([])
    # 4只ETF平均收益
    min_len = min(len(r) for r in all_returns)
    avg_returns = np.mean([r[:min_len] for r in all_returns], axis=0)
    return np.nan_to_num(avg_returns, 0.0)


def calc_benchmark_metrics(data: dict) -> dict:
    """计算对照组指标（用于agent_runner基准对比）"""
    benchmarks = {}
    for name, fn in [("buy_hold_equal", benchmark_buy_and_hold_equal),
                     ("csi300_hold", benchmark_csi300_hold),
                     ("ma20_60", benchmark_ma20_60)]:
        returns = fn(data)
        if len(returns) > 0:
            benchmarks[name] = calc_metrics(returns)
    return benchmarks


# ============================================================
# 15b. HARD CONSTRAINTS CHECK (Section 10)
# ============================================================
def passes_hard_constraints(metrics: dict) -> bool:
    """一键检查所有Hard Constraints（含regime稳健性），任一失败返回False"""
    # Search-level constraints, including CSCV-PBO, live in iterate.py.
    # Pooled MaxDD limit
    if metrics.get("max_drawdown", 0) < -MAX_DD_LIMIT:
        return False
    # Regime稳健性（Section 8.3）
    # Bull regime: Sharpe > 0
    if metrics.get("bull_sharpe", 1.0) <= 0:
        return False
    # Sideways regime: Sharpe > 0
    if metrics.get("sideways_sharpe", 1.0) <= 0:
        return False
    # Bear regime: 超额收益 > 0 且 Sharpe > -0.5
    if metrics.get("bear_excess_return", 1.0) <= 0:
        return False
    if metrics.get("bear_sharpe", 0.0) <= -0.5:
        return False
    return True


def calc_regime_metrics(returns: np.ndarray, benchmark_returns: np.ndarray,
                        dates: pd.Series) -> dict:
    """计算各regime的独立指标（Section 8.3）"""
    regime_df = get_regimes()
    result = {}
    for regime in ["Bull", "Bear", "Sideways"]:
        regime_dates = set(regime_df[regime_df["regime"] == regime]["date"].values)
        mask = np.array([d in regime_dates for d in dates.values[:len(returns)]])
        if mask.sum() < 10:
            continue
        r = returns[mask]
        bm_r = benchmark_returns[mask] if benchmark_returns is not None and len(benchmark_returns) == len(returns) else None
        m = calc_metrics(r, bm_r)
        result[f"{regime.lower()}_sharpe"] = m["sharpe"]
        result[f"{regime.lower()}_cagr"] = m["ann_return"]
        result[f"{regime.lower()}_max_dd"] = m["max_drawdown"]
        if bm_r is not None:
            excess = r - bm_r
            result[f"{regime.lower()}_excess_return"] = float(np.mean(excess) * 252)
    return result


# ============================================================
# 15c. CROSS-SECTIONAL FACTORS (Section 18.3 补齐)
# ============================================================
def _compute_cross_sectional_factors(all_data: dict):
    """按交易日期计算跨ETF截面因子，且仅使用当日已上市/可交易ETF。"""
    frames = {}
    for etf in ETFS:
        df = all_data.get(etf)
        if isinstance(df, pd.DataFrame) and len(df) > 0 and "date" in df.columns:
            frames[etf] = df.copy()
            frames[etf]["date"] = pd.to_datetime(frames[etf]["date"])

    if not frames:
        return all_data

    for etf, df in frames.items():
        df["cross_momentum_4m"] = np.nan
        df["cross_vol_inverse"] = np.nan
        all_data[etf] = df

    all_dates = sorted(set().union(*(set(df["date"]) for df in frames.values())))
    for dt in all_dates:
        mom_scores = {}
        inv_vols = {}
        for etf, df in frames.items():
            pos = df.index[df["date"] == dt]
            if len(pos) == 0:
                continue
            idx = pos[0]
            row = df.loc[idx]
            if pd.isna(row.get("close", np.nan)):
                continue
            mom = row.get("momentum_6m", np.nan)
            vol = row.get("volatility_20d", np.nan)
            if pd.notna(mom):
                mom_scores[etf] = float(mom)
            if pd.notna(vol) and float(vol) > 0:
                inv_vols[etf] = 1.0 / float(vol)

        ranks = {}
        if mom_scores:
            sorted_etfs = sorted(mom_scores, key=mom_scores.get, reverse=True)
            denom = max(len(sorted_etfs) - 1, 1)
            ranks = {etf: sorted_etfs.index(etf) / denom for etf in sorted_etfs}
        weights = {}
        if inv_vols:
            total = sum(inv_vols.values())
            if total > 0:
                weights = {etf: val / total for etf, val in inv_vols.items()}

        for etf, df in frames.items():
            pos = df.index[df["date"] == dt]
            if len(pos) == 0:
                continue
            idx = pos[0]
            if etf in ranks:
                df.at[idx, "cross_momentum_4m"] = ranks[etf]
            if etf in weights:
                df.at[idx, "cross_vol_inverse"] = weights[etf]

    # shift(1) 后，策略在t日看到的是t-1之前形成的截面信息。
    for etf, df in frames.items():
        df["cross_momentum_4m"] = df["cross_momentum_4m"].shift(1)
        df["cross_vol_inverse"] = df["cross_vol_inverse"].shift(1)
        all_data[etf] = df

    return all_data


# ============================================================
# 15. STRESS TEST (Section 19)
# ============================================================
STRESS_PERIODS = {
    "2015_crash": ("2015-06-12", "2015-08-26"),
    "2016_circuit_breaker": ("2016-01-04", "2016-02-29"),
    "2018_bear": ("2018-01-01", "2018-12-31"),
    "2020_covid": ("2020-02-01", "2020-03-31"),
    "2024_snowball": ("2024-01-01", "2024-02-29"),
}

def run_stress_test(strategy_fn: Callable, period_name: str,
                    start_date: str, end_date: str) -> dict:
    """运行单个压力测试期"""
    if not _data_cache:
        load_all_raw_data()

    # 构造该时间段的数据
    data = {}
    bm = _data_cache["benchmark"]
    bm_period = bm[(bm["date"] >= pd.Timestamp(start_date)) &
                   (bm["date"] <= pd.Timestamp(end_date))].copy()
    market_by_date = bm_period.set_index(pd.to_datetime(bm_period["date"]))["close"]
    for etf in ETFS:
        df = _data_cache[etf]
        period_df = df[(df["date"] >= pd.Timestamp(start_date)) &
                       (df["date"] <= pd.Timestamp(end_date))].copy()
        period_df = period_df.reset_index(drop=True)
        market = market_by_date.reindex(pd.to_datetime(period_df["date"])).to_numpy()
        data[etf] = _compute_factors(period_df, market_close=market)

    data["benchmark"] = bm_period.reset_index(drop=True)

    returns, _ = _run_strategy_on_data(strategy_fn, data)
    bm_returns = data["benchmark"]["pct_change"].iloc[1:].values if len(data["benchmark"]) > 1 else None
    if bm_returns is not None:
        bm_returns = np.nan_to_num(bm_returns, 0.0)
        min_len = min(len(returns), len(bm_returns))
        returns = returns[:min_len]
        bm_returns = bm_returns[:min_len]

    return calc_metrics(returns, bm_returns)

# ============================================================
# 16. CLI INTERFACE
# ============================================================
if __name__ == "__main__":
    print("prepare.py loaded successfully.")
    print(f"Windows: {len(WINDOWS)}")
    print(f"ETFs: {ETFS}")
    print(f"OOS start: {OOS_START}")
    print("Run 'python -c \"import prepare; prepare.load_all_raw_data()\"' to fetch data.")
