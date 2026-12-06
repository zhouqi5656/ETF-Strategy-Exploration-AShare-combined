"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_momentum_consensus_top3(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    values = {}
    last_row = prices_until_t.iloc[-1]
    for etf in ETFS:
        momentum_3m_column = f"{etf}_momentum_3m"
        momentum_6m_column = f"{etf}_momentum_6m"
        momentum_12m_column = f"{etf}_momentum_12m"
        has_price = etf in last_row.index
        has_momentum_3m = momentum_3m_column in last_row.index
        has_momentum_6m = momentum_6m_column in last_row.index
        has_momentum_12m = momentum_12m_column in last_row.index
        factor_presence = (
            has_momentum_3m,
            has_momentum_6m,
            has_momentum_12m,
        )
        if has_price != all(factor_presence):
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"momentum_3m={has_momentum_3m}, momentum_6m={has_momentum_6m}, "
                f"momentum_12m={has_momentum_12m}"
            )
        if not has_price:
            continue
        if pd.isna(last_row[etf]):
            continue
        momentum_3m = last_row[momentum_3m_column]
        momentum_6m = last_row[momentum_6m_column]
        momentum_12m = last_row[momentum_12m_column]
        if not (
            pd.api.types.is_number(momentum_3m)
            and pd.api.types.is_number(momentum_6m)
            and pd.api.types.is_number(momentum_12m)
        ):
            continue
        if (
            pd.isna(momentum_3m)
            or pd.isna(momentum_6m)
            or pd.isna(momentum_12m)
        ):
            continue
        if (
            float(momentum_3m) <= 0.0
            or float(momentum_6m) <= 0.0
            or float(momentum_12m) <= 0.0
        ):
            continue
        values[etf] = (
            float(momentum_3m),
            float(momentum_6m),
            float(momentum_12m),
        )

    if not values:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    frame = pd.DataFrame.from_dict(values, orient="index")
    percentile_rank = frame.rank(axis=0, pct=True, method="average")
    scores = percentile_rank.mean(axis=1).to_dict()
    selected = sorted(scores, key=scores.get, reverse=True)[:3]
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    weights = {etf: weight for etf in selected}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
