"""Round 45: breadth-gated regime switch (R44's 6m-momentum breadth signal),
with the risk-on leg upgraded from R44's single 12m-momentum Top5 to R40's
three-sleeve equal-weight ensemble (R33 long-MA mean reversion, R37
volatility compression, 12m momentum), each sleeve Top5. Risk-off leg
unchanged: Top5 lowest 20d volatility. Single-variable test of whether the
already-validated ensemble raises attack-phase returns enough to push pooled
CAGR over the 12% gate. Monthly rebalance, always fully invested."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
MA_WINDOW = 252
SHORT_WINDOW = 20
LONG_WINDOW = 120
TOP_N = 5
BREADTH_THRESHOLD = 0.5


def _sleeve_long_ma_reversion(prices_until_t, current):
    if len(prices_until_t) < MA_WINDOW:
        return {}
    scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns or pd.isna(current.get(etf)):
            continue
        series = prices_until_t[etf].tail(MA_WINDOW)
        if series.notna().sum() < MA_WINDOW * 0.9:
            continue
        long_ma = series.mean()
        price_val = current.get(etf)
        if pd.notna(long_ma) and long_ma > 0:
            scores[etf] = (price_val / long_ma) - 1.0
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _sleeve_vol_compression(prices_until_t, current):
    scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns or pd.isna(current.get(etf)):
            continue
        series = prices_until_t[etf].tail(LONG_WINDOW + 1)
        if series.notna().sum() < LONG_WINDOW * 0.8:
            continue
        rets = series.pct_change(fill_method=None).dropna()
        if len(rets) < LONG_WINDOW * 0.7:
            continue
        short_vol = rets.tail(SHORT_WINDOW).std()
        long_vol = rets.std()
        if pd.notna(short_vol) and pd.notna(long_vol) and long_vol > 0:
            scores[etf] = short_vol / long_vol
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _sleeve_momentum_12m(prices_until_t, current):
    scores = {}
    for etf in ETFS:
        mom_col = f"{etf}_momentum_12m"
        if etf not in prices_until_t.columns or mom_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        mom_val = current.get(mom_col)
        if pd.notna(price_val) and pd.notna(mom_val):
            scores[etf] = mom_val
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _risk_on_ensemble(prices_until_t, current):
    sleeves = [
        _sleeve_long_ma_reversion(prices_until_t, current),
        _sleeve_vol_compression(prices_until_t, current),
        _sleeve_momentum_12m(prices_until_t, current),
    ]
    n_sleeves = len(sleeves)
    combined = {}
    for sleeve in sleeves:
        for etf, w in sleeve.items():
            combined[etf] = combined.get(etf, 0.0) + w / n_sleeves
    return combined


def _risk_off_low_vol(prices_until_t, current):
    scores = {}
    for etf in ETFS:
        vol_col = f"{etf}_volatility_20d"
        if etf not in prices_until_t.columns or vol_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        vol_val = current.get(vol_col)
        if pd.notna(price_val) and pd.notna(vol_val) and vol_val > 0:
            scores[etf] = vol_val
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
    mom6 = {}
    for etf in ETFS:
        col = f"{etf}_momentum_6m"
        if etf not in prices_until_t.columns or col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        val = current.get(col)
        if pd.notna(price_val) and pd.notna(val):
            mom6[etf] = float(val)
    if not mom6:
        return {}
    breadth = sum(1 for v in mom6.values() if v > 0) / len(mom6)

    if breadth >= BREADTH_THRESHOLD:
        combined = _risk_on_ensemble(prices_until_t, current)
    else:
        combined = _risk_off_low_vol(prices_until_t, current)

    if not combined:
        return {}
    capped = {etf: min(w, MAX_SINGLE_POSITION) for etf, w in combined.items()}
    return capped


def strategy_breadth_gated_ensemble_monthly(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    signal_date = current.get("date")
    month_key = None
    if pd.notna(signal_date):
        ts = pd.Timestamp(signal_date)
        month_key = (ts.year, ts.month)

    if month_key is not None and month_key != state.get("_rebalance_month"):
        new_weights = _compute_target_weights(prices_until_t)
        state["_rebalance_month"] = month_key
        state["_target_weights"] = new_weights
        return new_weights

    return state.get("_target_weights", {})
# === ALLOWED ZONE END ===
