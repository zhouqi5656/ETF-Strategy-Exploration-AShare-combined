"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_six_minus_one_momentum(prices_until_t, state):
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
        recent_col = f"{etf}_momentum_1m"
        medium_col = f"{etf}_momentum_6m"
        for factor_col in (recent_col, medium_col):
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        recent = row.get(recent_col)
        medium = row.get(medium_col)
        if pd.notna(row.get(etf)) and pd.notna(recent) and pd.notna(medium) and 1.0 + float(recent) > 0.0:
            scores[etf] = (1.0 + float(medium)) / (1.0 + float(recent)) - 1.0
    selected = sorted(scores, key=scores.get, reverse=True)[:5]
    weights = ({etf: 1.0 / len(selected) for etf in selected} if selected else {})
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
