"""Round 50: breadth-gated regime switch, regime-signal window shortened.
Attack leg unchanged from R44 (single 12m momentum Top5, best pooled-return
version so far). Defensive leg unchanged from R44 (single lowest-20d-
volatility Top5). Only the regime breadth signal is changed: instead of
R44's 6-month momentum breadth (>=50% of tradable ETFs with positive 6m
momentum => bull), use 3-month momentum breadth. Single-variable test:
does a shorter-horizon regime signal react faster to bear-market onset
(e.g. the early-2015 crash) and reduce drawdown exposure, thereby raising
pooled CAGR vs. R44. Monthly rebalance, always fully invested."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 5
BREADTH_THRESHOLD = 0.5


def _risk_on_momentum_12m(prices_until_t, current):
    scores = {}
    for etf in ETFS:
        col = f"{etf}_momentum_12m"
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
    mom3 = {}
    for etf in ETFS:
        col = f"{etf}_momentum_3m"
        if etf not in prices_until_t.columns or col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        val = current.get(col)
        if pd.notna(price_val) and pd.notna(val):
            mom3[etf] = float(val)
    if not mom3:
        return {}
    breadth = sum(1 for v in mom3.values() if v > 0) / len(mom3)

    if breadth >= BREADTH_THRESHOLD:
        combined = _risk_on_momentum_12m(prices_until_t, current)
    else:
        combined = _risk_off_low_vol(prices_until_t, current)

    if not combined:
        return {}
    capped = {etf: min(w, MAX_SINGLE_POSITION) for etf, w in combined.items()}
    return capped


def strategy_breadth_gated_3m_regime_signal_monthly(prices_until_t, state):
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
