"""
oos_validate.py — 冻结赢家的封存样本外验证

用法:
  python oos_validate.py

只有在60轮搜索、正式审计和赢家冻结全部结束，并获得明确授权后才可运行。
"""
import os, sys, json, importlib.util, hashlib
import numpy as np
import pandas as pd

import prepare
from prepare import ETFS, _compute_factors, seed_everything

OOS_START = pd.Timestamp(prepare.OOS_START)
OOS_END = pd.Timestamp(prepare.OOS_END)
LOOKBACK_START = pd.Timestamp("2021-01-01")
FROZEN_STRATEGY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "outputs", "final_strategy.py")
FROZEN_METRICS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "outputs", "final_metrics.json")
MIN_OOS_TRADING_DAYS = 300


def load_oos_data() -> dict:
    """加载OOS期间数据（含因子计算所需的回看期）"""
    prepare._data_cache.clear()
    prepare.load_local_raw_data(end_date=OOS_END.strftime("%Y%m%d"))

    required_series = list(ETFS) + ["benchmark", "csi_all_share"]
    for label in required_series:
        frame = prepare._data_cache.get(label)
        if frame is None or frame.empty:
            raise RuntimeError(f"Missing required OOS data: {label}")
        dates = pd.to_datetime(frame["date"])
        if dates.max() > OOS_END:
            raise RuntimeError(f"Post-OOS data loaded for {label}: {dates.max().date()}")
        if dates.max() != OOS_END:
            raise RuntimeError(
                f"Incomplete OOS data for {label}: last date {dates.max().date()}, "
                f"expected {OOS_END.date()}"
            )
    anchor_dates = pd.DatetimeIndex(pd.to_datetime(prepare._data_cache["benchmark"]["date"]))
    anchor_oos_dates = anchor_dates[
        (anchor_dates >= OOS_START) & (anchor_dates <= OOS_END)
    ]
    for label in required_series:
        series_dates = pd.DatetimeIndex(pd.to_datetime(prepare._data_cache[label]["date"]))
        if series_dates.hasnans or series_dates.has_duplicates or not series_dates.is_monotonic_increasing:
            raise RuntimeError(f"Invalid date index for {label}")
        series_oos_dates = series_dates[
            (series_dates >= OOS_START) & (series_dates <= OOS_END)
        ]
        if not series_oos_dates.equals(anchor_oos_dates):
            missing = len(anchor_oos_dates.difference(series_oos_dates))
            extra = len(series_oos_dates.difference(anchor_oos_dates))
            raise RuntimeError(
                f"Incomplete OOS calendar for {label}: missing={missing}, extra={extra}"
            )

    end_date = OOS_END  # 只跑到指定截止日
    result = {}
    for etf in ETFS:
        df = prepare._data_cache[etf].copy()
        # 取回看期+OOS期间的数据
        mask = (df["date"] >= LOOKBACK_START) & (df["date"] <= end_date)
        etf_df = df[mask].copy().reset_index(drop=True)
        result[etf] = etf_df

    bm = prepare._data_cache["benchmark"].copy()
    mask = (bm["date"] >= LOOKBACK_START) & (bm["date"] <= end_date)
    result["benchmark"] = bm[mask].copy().reset_index(drop=True)

    if "csi_all_share" in prepare._data_cache:
        csi = prepare._data_cache["csi_all_share"].copy()
    else:
        csi = prepare._data_cache[prepare.CSI_ALL_SHARE].copy() if prepare.CSI_ALL_SHARE in prepare._data_cache else None
    if csi is not None:
        mask = (csi["date"] >= LOOKBACK_START) & (csi["date"] <= end_date)
        result["csi_all_share"] = csi[mask].copy().reset_index(drop=True)

    result["_meta"] = {
        "oos_start": str(OOS_START.date()),
        "data_end": str(end_date.date()),
        "lookback_start": str(LOOKBACK_START.date()),
    }
    return result


def run_oos_backtest(strategy_fn, data: dict) -> dict:
    """用共享引擎在封印 OOS 期间运行并评估策略。

    交易执行、日期切片、自然日 CAGR、基准对齐、PSR 和边界换手率
    均复用 prepare，避免与 walk-forward 窗口产生口径漂移。OOS 不增加
    trial count；批量比较时应向所有候选传入同一个冻结值。
    """
    for etf in ETFS:
        if etf in data:
            data[etf] = _compute_factors(data[etf])
    data = prepare._compute_cross_sectional_factors(data)

    returns, weights_history = prepare._run_strategy_on_data(strategy_fn, data)
    if len(returns) == 0:
        return {"error": "insufficient data"}

    evaluated = prepare._evaluate_backtest_period(
        returns,
        weights_history,
        data,
        OOS_START,
        OOS_END,
        n_trials=1,
    )
    if "error" in evaluated:
        return evaluated

    metrics = evaluated["metrics"]
    oos_returns = evaluated["returns"]
    bm_returns = evaluated["benchmark_returns"]
    nav = evaluated["nav"]
    bm_nav = evaluated["benchmark_nav"]
    oos_dates = evaluated["dates"]

    actual_dates = pd.DatetimeIndex(pd.to_datetime(oos_dates))
    benchmark_dates = pd.DatetimeIndex(pd.to_datetime(data["benchmark"]["date"]))
    expected_dates = benchmark_dates[
        (benchmark_dates >= OOS_START) & (benchmark_dates <= OOS_END)
    ]
    if len(actual_dates) < MIN_OOS_TRADING_DAYS:
        return {"error": f"incomplete OOS period: only {len(actual_dates)} trading days"}
    if not actual_dates.equals(expected_dates):
        return {"error": "strategy return dates do not match the complete benchmark calendar"}
    if actual_dates[-1] != OOS_END:
        return {
            "error": f"OOS return path ends {actual_dates[-1].date()}, expected {OOS_END.date()}"
        }

    print(f"  Full backtest returns: {len(returns)} days")
    print(f"  OOS: {pd.Timestamp(oos_dates[0]).date()}..{pd.Timestamp(oos_dates[-1]).date()} "
          f"({len(oos_returns)} trading days)")
    print(f"  Strategy cum: {np.prod(1 + oos_returns) - 1:+.4f}")
    if bm_returns is not None:
        print(f"  Benchmark cum: {np.prod(1 + bm_returns) - 1:+.4f}")

    return metrics, oos_returns, bm_returns, nav, bm_nav, oos_dates


def print_oos_report(metrics, oos_returns, bm_returns, nav, bm_nav, dates, strategy_name=""):
    """打印OOS验证报告"""
    print("\n" + "=" * 70)
    print(f"OOS VALIDATION REPORT: {strategy_name}")
    print(f"Period: 2025-01-01 ~ {pd.Timestamp(dates[-1]).date()}")
    print(f"Trading Days: {len(oos_returns)}")
    print("=" * 70)

    excess = metrics["ann_return"] - metrics.get("benchmark_ann_return", 0)

    print(f"\n{'Metric':<35s} {'Strategy':>12s} {'Benchmark':>12s}")
    print("-" * 60)
    print(f"{'Annualized Return':<35s} {metrics['ann_return']:>+11.2%} {metrics.get('benchmark_ann_return',0):>+11.2%}")
    print(f"{'Annualized Volatility':<35s} {metrics['ann_volatility']:>11.2%} {'N/A':>12s}")
    print(f"{'Sharpe Ratio':<35s} {metrics['sharpe']:>12.4f} {metrics.get('benchmark_sharpe',0):>12.4f}")
    print(f"{'Max Drawdown':<35s} {metrics['max_drawdown']:>11.2%} {metrics.get('benchmark_max_drawdown',0):>11.2%}")
    print(f"{'Excess Return (annualized)':<35s} {excess:>+11.2%}")
    print(f"{'Excess Sharpe':<35s} {metrics.get('excess_sharpe',0):>12.4f}")
    print(f"{'PSR':<35s} {metrics.get('psr',0):>12.4f}")
    print(f"{'Win Rate':<35s} {metrics.get('win_rate',0):>11.2%}")
    print(f"{'P/L Ratio':<35s} {metrics.get('profit_loss_ratio',0):>12.4f}")
    print(f"{'Average Invested Weight':<35s} {metrics.get('avg_invested_weight',0):>11.2%}")
    print(f"{'Annual Turnover':<35s} {metrics.get('annual_turnover',0):>11.1f}x")
    print(f"{'Sortino':<35s} {metrics.get('sortino',0):>12.4f}")
    print(f"{'Calmar':<35s} {metrics.get('calmar',0):>12.4f}")

    # 净值统计
    print(f"\n--- NAV Statistics ---")
    print(f"  Final NAV (strategy): {nav[-1]:.4f} ({(nav[-1]-1)*100:+.2f}%)")
    if bm_nav is not None:
        print(f"  Final NAV (benchmark): {bm_nav[-1]:.4f} ({(bm_nav[-1]-1)*100:+.2f}%)")
    print(f"  Peak NAV: {nav.max():.4f}")
    print(f"  Trough NAV: {nav.min():.4f}")

    # 月度收益
    print(f"\n--- Monthly Returns ---")
    dates_ts = pd.to_datetime(dates)
    months = pd.Series(dates_ts).dt.to_period("M").unique()
    monthly_rets = []
    for m in months:
        mask = pd.Series(dates_ts).dt.to_period("M") == m
        m_ret = np.prod(1 + oos_returns[mask.values]) - 1
        bm_m_ret = np.prod(1 + bm_returns[mask.values]) - 1 if bm_returns is not None else 0
        monthly_rets.append((str(m), m_ret, bm_m_ret))
        excess_m = m_ret - bm_m_ret
        print(f"  {m}: Strategy={m_ret:+.2%}, Benchmark={bm_m_ret:+.2%}, Excess={excess_m:+.2%}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    seed_everything(42)

    # 加载策略
    if len(sys.argv) != 1:
        print("ERROR: strategy overrides are disabled; validator is bound to the frozen winner")
        sys.exit(2)

    if not os.path.isfile(FROZEN_STRATEGY_FILE) or not os.path.isfile(FROZEN_METRICS_FILE):
        raise RuntimeError("Frozen strategy or final metrics are missing")
    with open(FROZEN_METRICS_FILE, "r", encoding="utf-8") as handle:
        frozen_manifest = json.load(handle)
    strategy_name = str(frozen_manifest.get("candidate_id", "frozen_winner"))
    winner_round = int(frozen_manifest["winner_round"])
    expected_hash = str(frozen_manifest["code_hash"])

    with open(FROZEN_STRATEGY_FILE, "r", encoding="utf-8") as handle:
        frozen_source = handle.read()
    source_md5 = hashlib.md5(frozen_source.encode("utf-8")).hexdigest()
    if not source_md5.startswith(expected_hash):
        raise RuntimeError(
            f"Frozen strategy hash mismatch: {source_md5} does not match {expected_hash}"
        )

    print(f"Loading {strategy_name} from {FROZEN_STRATEGY_FILE}...")
    spec = importlib.util.spec_from_file_location("train_mod", FROZEN_STRATEGY_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # 自动找strategy_函数
    strategy_fn = None
    for n in dir(mod):
        a = getattr(mod, n)
        if callable(a) and n.startswith("strategy_"):
            strategy_fn = a
            break
    if strategy_fn is None:
        print("ERROR: no strategy_ function found")
        sys.exit(1)
    print(f"  Strategy: {strategy_fn.__name__}")

    # 加载OOS数据
    print("\nLoading data (including lookback period)...")
    data = load_oos_data()
    print(f"  OOS start: {data['_meta']['oos_start']}")
    print(f"  Data end: {data['_meta']['data_end']}")
    print(f"  Lookback: from {data['_meta']['lookback_start']}")

    # 运行OOS回测
    print("\nRunning OOS backtest...")
    result = run_oos_backtest(strategy_fn, data)
    if isinstance(result, dict) and "error" in result:
        print(f"ERROR: {result['error']}")
        sys.exit(1)

    metrics, oos_returns, bm_returns, nav, bm_nav, dates = result

    # 打印报告
    print_oos_report(metrics, oos_returns, bm_returns, nav, bm_nav, dates, strategy_name)

    # 保存结果
    oos_result = {
        "candidate_id": strategy_name,
        "winner_round": winner_round,
        "frozen_source": os.path.relpath(FROZEN_STRATEGY_FILE, os.path.dirname(__file__)),
        "code_hash": source_md5[:8],
        "source_md5": source_md5,
        "oos_period": f"2025-01-01 ~ {pd.Timestamp(dates[-1]).date()}",
        "trading_days": int(len(oos_returns)),
        "metrics": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, np.floating))},
    }
    out_file = "runs/oos_validation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(oos_result, f, indent=2, default=str, ensure_ascii=False)
    print(f"\nResults saved to {out_file}")
