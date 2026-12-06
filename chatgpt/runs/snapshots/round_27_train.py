"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_positive_day_breadth(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})

    breadth_scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        history = prices_until_t[etf].dropna().tail(121)
        if len(history) < 61:
            continue
        daily_returns = history.pct_change().dropna()
        if len(daily_returns) < 60:
            continue
        breadth_scores[etf] = float((daily_returns > 0.0).mean())

    selected = sorted(breadth_scores, key=breadth_scores.get, reverse=True)[:5]
    if selected:
        weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
        weights = {etf: weight for etf in selected}
    else:
        weights = {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
