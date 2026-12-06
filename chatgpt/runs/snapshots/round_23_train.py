"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_persistent_multi_horizon_trend(prices_until_t, state):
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
        medium_col = f"{etf}_momentum_6m"
        long_col = f"{etf}_momentum_12m"
        for factor_col in (medium_col, long_col):
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        medium = row.get(medium_col)
        long_term = row.get(long_col)
        if pd.notna(row.get(etf)) and pd.notna(medium) and pd.notna(long_term):
            scores[etf] = min(float(medium), float(long_term))
    selected = sorted(scores, key=scores.get, reverse=True)[:5]
    weights = ({etf: 1.0 / len(selected) for etf in selected} if selected else {})
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
