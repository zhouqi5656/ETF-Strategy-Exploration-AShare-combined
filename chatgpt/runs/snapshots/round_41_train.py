"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_calendar_seasonality(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})

    scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        history = prices_until_t[["date", etf]].dropna()
        if len(history) < 252:
            continue
        monthly = history.set_index("date")[etf].resample("ME").last().dropna()
        monthly_returns = monthly.pct_change().dropna()
        seasonal = monthly_returns[monthly_returns.index.month == date.month]
        if len(seasonal) >= 3 and pd.notna(seasonal.mean()):
            scores[etf] = float(seasonal.mean())

    selected = sorted(scores, key=scores.get, reverse=True)[:5]
    if selected:
        weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
        weights = {etf: weight for etf in selected}
    else:
        weights = {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
