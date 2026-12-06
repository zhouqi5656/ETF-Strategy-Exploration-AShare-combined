"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_three_horizon_trend_top3(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    scores = {}
    last_row = prices_until_t.iloc[-1]
    for etf in ETFS:
        factor_columns = (
            f"{etf}_momentum_3m",
            f"{etf}_momentum_6m",
            f"{etf}_momentum_12m",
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
        long_momentum = last_row[factor_columns[2]]
        if not (
            pd.api.types.is_number(short_momentum)
            and pd.api.types.is_number(medium_momentum)
            and pd.api.types.is_number(long_momentum)
        ):
            continue
        if (
            float(short_momentum) > 0.0
            and float(medium_momentum) > 0.0
            and float(long_momentum) > 0.0
        ):
            scores[etf] = float(medium_momentum)

    selected = sorted(scores, key=scores.get, reverse=True)[:3]
    if not selected:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    weights = {etf: weight for etf in selected}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
