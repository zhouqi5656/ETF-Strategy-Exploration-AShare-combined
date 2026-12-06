"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_relative_momentum_rotation(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    last_row = prices_until_t.iloc[-1]
    momentum_values = {}
    for etf in ETFS:
        momentum_column = f"{etf}_momentum_6m"
        has_price = etf in last_row.index
        has_factor = momentum_column in last_row.index
        if has_price != has_factor:
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"momentum_6m={has_factor}"
            )
        if not has_price or pd.isna(last_row[etf]):
            continue
        momentum = last_row[momentum_column]
        if pd.isna(momentum):
            continue
        momentum_values[etf] = float(momentum)

    if len(momentum_values) < 3:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    cross_section_median = float(pd.Series(momentum_values).median())
    relative_scores = {
        etf: momentum - cross_section_median
        for etf, momentum in momentum_values.items()
        if momentum > cross_section_median
    }
    selected = sorted(relative_scores, key=relative_scores.get, reverse=True)[:3]
    total_score = sum(relative_scores[etf] for etf in selected)
    if total_score <= 0.0:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    weights = {
        etf: min(relative_scores[etf] / total_score, MAX_SINGLE_POSITION)
        for etf in selected
    }
    weight_sum = sum(weights.values())
    if weight_sum <= 0.0:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    weights = {etf: weight / weight_sum for etf, weight in weights.items()}

    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
