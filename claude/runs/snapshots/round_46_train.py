"""Round 46: Donchian 60-day channel position (breakout continuation),
distinct from all previously tested mechanisms (12m/6m/3m/1m momentum,
252-day MA mean reversion, 20d/120d volatility compression, 120-day return
skewness). Selects the ETFs currently positioned highest within their own
trailing 60-day high/low range -- a trend/breakout-following signal, as
opposed to R33's mean-reversion-to-long-average signal. Monthly rebalance,
single new mechanism, no stacking."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 10


def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        col = f"{etf}_donchian_position_60"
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
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}


def strategy_donchian_breakout_monthly(prices_until_t, state):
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
