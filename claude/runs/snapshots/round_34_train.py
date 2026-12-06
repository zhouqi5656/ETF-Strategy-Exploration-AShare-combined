"""Round 34: time-series (absolute) momentum filter, monthly rebalance.
Binary own-trend filter on raw 12m total return sign -- distinct from R2
(cross-sectional Top-N ranking) and R5 (ma20/ma60 crossover rather than raw
return sign)."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
    eligible = []
    for etf in ETFS:
        mom_col = f"{etf}_momentum_12m"
        if etf not in prices_until_t.columns or mom_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        mom_val = current.get(mom_col)
        if pd.notna(price_val) and pd.notna(mom_val) and mom_val > 0:
            eligible.append(etf)
    if not eligible:
        return {}
    weight = min(1.0 / len(eligible), MAX_SINGLE_POSITION)
    return {etf: weight for etf in eligible}


def strategy_absolute_momentum_filter_monthly(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    signal_date = current.get("date")
    month_key = None
    if pd.notna(signal_date):
        ts = pd.Timestamp(signal_date)
        month_key = (ts.year, ts.month)

    last_month = state.get("_rebalance_month")
    if month_key is not None and month_key != last_month:
        new_weights = _compute_target_weights(prices_until_t)
        state["_rebalance_month"] = month_key
        state["_target_weights"] = new_weights
        return new_weights

    return state.get("_target_weights", {})
# === ALLOWED ZONE END ===
