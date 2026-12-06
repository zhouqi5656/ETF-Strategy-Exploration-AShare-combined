"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_momentum_breadth_rank(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})

    candidates = []
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        momentum_col = f"{etf}_momentum_12m"
        if momentum_col not in prices_until_t.columns:
            raise KeyError(f"required factor missing: {momentum_col}")
        history = prices_until_t[etf].dropna().tail(121)
        if len(history) < 61:
            continue
        daily_returns = history.pct_change().dropna()
        if len(daily_returns) < 60 or pd.isna(row.get(momentum_col)):
            continue
        breadth = float((daily_returns > 0.0).mean())
        candidates.append((etf, float(row[momentum_col]), breadth))

    if candidates:
        momentum_values = [item[1] for item in candidates]
        breadth_values = [item[2] for item in candidates]
        momentum_rank = pd.Series(momentum_values).rank(pct=True, method="average")
        breadth_rank = pd.Series(breadth_values).rank(pct=True, method="average")
        scores = {
            item[0]: float((momentum_rank.iloc[i] + breadth_rank.iloc[i]) / 2.0)
            for i, item in enumerate(candidates)
        }
        selected = sorted(scores, key=scores.get, reverse=True)[:5]
    else:
        selected = []

    if selected:
        weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
        weights = {etf: weight for etf in selected}
    else:
        weights = {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
