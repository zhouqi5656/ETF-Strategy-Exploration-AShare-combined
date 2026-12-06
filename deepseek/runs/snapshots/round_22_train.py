"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_aligned_momentum_correlation_blend(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    momentum_scores = {}
    correlation_scores = {}
    last_row = prices_until_t.iloc[-1]
    for etf in ETFS:
        factor_columns = (
            f"{etf}_momentum_3m",
            f"{etf}_momentum_6m",
            f"{etf}_correlation_to_market_60d",
        )
        has_price = etf in last_row.index
        has_factors = all(column in last_row.index for column in factor_columns)
        if has_price != has_factors:
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"factors={has_factors}"
            )
        if not has_price:
            continue
        if pd.isna(last_row[etf]):
            continue
        short_momentum = last_row[factor_columns[0]]
        medium_momentum = last_row[factor_columns[1]]
        correlation = last_row[factor_columns[2]]
        if not (
            pd.api.types.is_number(short_momentum)
            and pd.api.types.is_number(medium_momentum)
            and pd.api.types.is_number(correlation)
        ):
            continue
        correlation_scores[etf] = float(correlation)
        if float(short_momentum) > 0.0 and float(medium_momentum) > 0.0:
            momentum_scores[etf] = float(medium_momentum)

    momentum_selected = sorted(
        momentum_scores, key=momentum_scores.get, reverse=True
    )[:3]
    correlation_selected = sorted(correlation_scores, key=correlation_scores.get)[:5]
    if not momentum_selected or not correlation_selected:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    weights = {}
    momentum_weight = 0.5 / len(momentum_selected)
    correlation_weight = 0.5 / len(correlation_selected)
    for etf in momentum_selected:
        weights[etf] = weights.get(etf, 0.0) + momentum_weight
    for etf in correlation_selected:
        weights[etf] = weights.get(etf, 0.0) + correlation_weight
    weights = {
        etf: min(weight, MAX_SINGLE_POSITION)
        for etf, weight in weights.items()
    }
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
