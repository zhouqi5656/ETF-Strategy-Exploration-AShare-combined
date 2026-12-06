"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_six_month_downside_efficiency(prices_until_t, state):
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
        momentum_col = f"{etf}_momentum_6m"
        downside_col = f"{etf}_downside_volatility_60d"
        for factor_col in (momentum_col, downside_col):
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        momentum = row.get(momentum_col)
        downside = row.get(downside_col)
        if pd.notna(momentum) and pd.notna(downside) and float(downside) > 1e-10:
            scores[etf] = float(momentum) / float(downside)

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
