"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_equal_weight_start(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    available = [
        etf for etf in ETFS
        if etf in prices_until_t.columns and pd.notna(current.get(etf))
    ]
    if not available:
        return {}
    weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
    return {etf: weight for etf in available}
# === ALLOWED ZONE END ===
