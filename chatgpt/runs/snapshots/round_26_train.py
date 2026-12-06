"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_multi_horizon_consensus(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})

    horizons = ("1m", "3m", "6m", "12m")
    scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        factor_cols = [f"{etf}_momentum_{horizon}" for horizon in horizons]
        for factor_col in factor_cols:
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        values = [row.get(factor_col) for factor_col in factor_cols]
        if (
            pd.notna(row.get(etf))
            and all(pd.notna(value) for value in values)
            and all(float(value) > 0.0 for value in values)
        ):
            scores[etf] = min(float(value) for value in values)

    selected = sorted(scores, key=scores.get, reverse=True)[:3]
    if selected:
        weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
        weights = {etf: weight for etf in selected}
    else:
        weights = {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
