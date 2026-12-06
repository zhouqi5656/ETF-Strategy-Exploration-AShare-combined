"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_cross_sectional_momentum(prices_until_t, state):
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
        factor_col = f"{etf}_momentum_12m"
        if factor_col not in prices_until_t.columns:
            raise KeyError(f"required factor missing: {factor_col}")
        if pd.notna(row.get(etf)):
            value = row.get(factor_col)
            if pd.notna(value):
                scores[etf] = float(value)
    selected = sorted(scores, key=scores.get, reverse=True)[:5]
    weights = ({etf: 1.0 / len(selected) for etf in selected}
               if selected else {})
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
