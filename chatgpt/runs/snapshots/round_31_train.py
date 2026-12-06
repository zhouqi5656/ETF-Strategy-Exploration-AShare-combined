"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_market_breadth_timing(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})

    available = []
    positive_paths = 0
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        history = prices_until_t[etf].dropna().tail(61)
        if len(history) < 61:
            continue
        start_price = float(history.iloc[0])
        end_price = float(history.iloc[-1])
        if start_price <= 0.0:
            continue
        available.append(etf)
        if end_price > start_price:
            positive_paths += 1

    market_breadth = positive_paths / len(available) if available else 0.0
    if available and market_breadth >= 0.5:
        weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
        weights = {etf: weight for etf in available}
    else:
        weights = {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
