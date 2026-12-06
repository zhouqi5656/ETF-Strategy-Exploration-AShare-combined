"""Round 11 (mandatory directional explore): market-breadth timing overlay.

Materially different mechanism vs R1-R10: instead of selecting/weighting
individual ETFs by a cross-sectional factor rank, or scaling exposure by
volatility (R10), this scales the SAME equal-weight base book by the
fraction of tradable ETFs currently showing positive 6-month momentum
(breadth). No per-asset selection, no volatility input.
"""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_breadth_timing(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    available = []
    positive = 0
    valid = 0
    for etf in ETFS:
        mom_col = f"{etf}_momentum_6m"
        price_val = current.get(etf)
        if pd.isna(price_val):
            continue
        available.append(etf)
        if mom_col in prices_until_t.columns:
            mom_val = current.get(mom_col)
            if pd.notna(mom_val):
                valid += 1
                if mom_val > 0:
                    positive += 1
    if not available:
        return {}
    breadth = (positive / valid) if valid > 0 else 1.0
    base_weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
    return {etf: base_weight * breadth for etf in available}
# === ALLOWED ZONE END ===
