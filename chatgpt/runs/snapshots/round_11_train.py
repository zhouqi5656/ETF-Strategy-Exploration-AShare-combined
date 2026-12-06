"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_inverse_volatility_budget(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})
    inverse_risk = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        factor_col = f"{etf}_volatility_20d"
        if factor_col not in prices_until_t.columns:
            raise KeyError(f"required factor missing: {factor_col}")
        value = row.get(factor_col)
        if pd.notna(row.get(etf)) and pd.notna(value) and float(value) > 0.0:
            inverse_risk[etf] = 1.0 / float(value)
    total = sum(inverse_risk.values())
    weights = ({etf: value / total for etf, value in inverse_risk.items()}
               if total > 0.0 else {})
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
