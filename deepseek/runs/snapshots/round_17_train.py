"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import numpy as np
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_aligned_momentum_top3_inverse_vol(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    scores = {}
    volatilities = {}
    last_row = prices_until_t.iloc[-1]
    for etf in ETFS:
        factor_columns = (
            f"{etf}_momentum_3m",
            f"{etf}_momentum_6m",
            f"{etf}_volatility_20d",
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
        volatility = last_row[factor_columns[2]]
        if not (
            pd.api.types.is_number(short_momentum)
            and pd.api.types.is_number(medium_momentum)
            and pd.api.types.is_number(volatility)
        ):
            continue
        if (
            float(short_momentum) > 0.0
            and float(medium_momentum) > 0.0
            and float(volatility) > 0.0
        ):
            scores[etf] = float(medium_momentum)
            volatilities[etf] = float(volatility)

    selected = sorted(scores, key=scores.get, reverse=True)[:3]
    if not selected:
        return {}
    inverse_vol = np.array([1.0 / volatilities[etf] for etf in selected])
    raw_weights = inverse_vol / inverse_vol.sum()
    raw_weights = np.minimum(raw_weights, MAX_SINGLE_POSITION)
    normalized_weights = raw_weights / raw_weights.sum()
    weights = {
        etf: float(weight)
        for etf, weight in zip(selected, normalized_weights)
    }
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
