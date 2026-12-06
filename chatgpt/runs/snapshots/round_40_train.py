"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_market_neutralized_momentum(prices_until_t, state):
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
        momentum_col = f"{etf}_momentum_12m"
        correlation_col = f"{etf}_correlation_to_market_60d"
        for factor_col in (momentum_col, correlation_col):
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        momentum = row.get(momentum_col)
        correlation = row.get(correlation_col)
        denominator = 1.0 + float(correlation) if pd.notna(correlation) else float("nan")
        if pd.notna(momentum) and pd.notna(denominator) and denominator > 0.05:
            scores[etf] = float(momentum) / denominator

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
