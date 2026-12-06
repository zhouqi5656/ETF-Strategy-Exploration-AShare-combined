"""Round 49: breadth-gated regime switch (R44 framework retained unchanged:
regime signal = 6m-momentum breadth >= 0.5, defensive leg = formula-based
lowest-20d-volatility Top5). Single-variable test: the risk-on (attack) leg
uses 6-month momentum Top5 instead of R44's 12-month momentum Top5, i.e. the
attack horizon is aligned with the regime-signal horizon and reacts faster.
Does a shorter single-horizon attack leg raise pooled CAGR. Monthly
rebalance, always fully invested."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 5
BREADTH_THRESHOLD = 0.5


def _risk_on_momentum_6m(prices_until_t, current):
    scores = {}
    for etf in ETFS:
        col = f"{etf}_momentum_6m"
        if etf not in prices_until_t.columns or col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        val = current.get(col)
        if pd.notna(price_val) and pd.notna(val):
            scores[etf] = float(val)
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _risk_off_low_vol(prices_until_t, current):
    scores = {}
    for etf in ETFS:
        vol_col = f"{etf}_volatility_20d"
        if etf not in prices_until_t.columns or vol_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        vol_val = current.get(vol_col)
        if pd.notna(price_val) and pd.notna(vol_val) and vol_val > 0:
            scores[etf] = float(vol_val)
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
        combined = _risk_on_momentum_6m(prices_until_t, current)
    else:
        combined = _risk_off_low_vol(prices_until_t, current)

    if not combined:
        return {}
    capped = {etf: min(w, MAX_SINGLE_POSITION) for etf, w in combined.items()}
    return capped


def strategy_breadth_gated_momentum_6m_attack_monthly(prices_until_t, state):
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
