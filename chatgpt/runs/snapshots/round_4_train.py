"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_short_reversal(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    week_key = (date.year, int(date.isocalendar().week))
    if state.get("week_key") == week_key:
        return state.get("weights", {})
    scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        factor_col = f"{etf}_short_reversal_5d"
        if factor_col not in prices_until_t.columns:
            raise KeyError(f"required factor missing: {factor_col}")
        value = row.get(factor_col)
        if pd.notna(row.get(etf)) and pd.notna(value):
            scores[etf] = float(value)
    selected = sorted(scores, key=scores.get, reverse=True)[:5]
    weights = ({etf: 1.0 / len(selected) for etf in selected} if selected else {})
    state["week_key"] = week_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
