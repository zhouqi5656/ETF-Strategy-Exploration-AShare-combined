"""Round 18: calendar-based turn-of-month overlay (no price/volume factor input)."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
OFF_PERIOD_SCALE = 0.30

def strategy_turn_of_month(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    available = [etf for etf in ETFS if pd.notna(current.get(etf))]
    if not available:
        return {}
    base_weight = min(1.0 / len(available), MAX_SINGLE_POSITION)

    signal_date = current.get("date")
    scale = OFF_PERIOD_SCALE
    if pd.notna(signal_date):
        day = pd.Timestamp(signal_date).day
        days_in_month = pd.Timestamp(signal_date).days_in_month
        if day <= 3 or day >= days_in_month - 2:
            scale = 1.0

    return {etf: base_weight * scale for etf in available}
# === ALLOWED ZONE END ===
