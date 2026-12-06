"""Round 25: day-of-week seasonality (Monday underweight), distinct calendar
granularity from R18 (turn-of-month, monthly granularity)."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
MONDAY_SCALE = 0.50

def strategy_weekday_seasonality(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    available = [etf for etf in ETFS if pd.notna(current.get(etf))]
    if not available:
        return {}
    base_weight = min(1.0 / len(available), MAX_SINGLE_POSITION)

    signal_date = current.get("date")
    scale = 1.0
    if pd.notna(signal_date):
        weekday = pd.Timestamp(signal_date).weekday()
        if weekday == 0:
            scale = MONDAY_SCALE

    return {etf: base_weight * scale for etf in available}
# === ALLOWED ZONE END ===
