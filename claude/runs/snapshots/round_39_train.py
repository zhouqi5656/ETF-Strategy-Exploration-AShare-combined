"""Round 39: volume-confirmed momentum. Tests the interaction/confirmation
between momentum direction (R2/R16) and recent volume expansion (R9) --
neither was tested before as a joint confirmation signal, only separately.
Monthly rebalance."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
    eligible = []
    for etf in ETFS:
        mom_col = f"{etf}_momentum_6m"
        amt_col = f"{etf}_amount_ratio_5_60"
        if etf not in prices_until_t.columns:
            continue
        if mom_col not in prices_until_t.columns or amt_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        mom_val = current.get(mom_col)
        amt_val = current.get(amt_col)
        if pd.notna(price_val) and pd.notna(mom_val) and pd.notna(amt_val):
            if mom_val > 0 and amt_val > 1.0:
                eligible.append(etf)
    if not eligible:
        return {}
    weight = min(1.0 / len(eligible), MAX_SINGLE_POSITION)
    return {etf: weight for etf in eligible}


def strategy_volume_confirmed_momentum_monthly(prices_until_t, state):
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
