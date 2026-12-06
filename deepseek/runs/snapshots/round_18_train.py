"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_aligned_breadth_momentum_top5(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    scores = {}
    eligible_count = 0
    available_count = 0
    last_row = prices_until_t.iloc[-1]
    for etf in ETFS:
        factor_columns = (
            f"{etf}_momentum_3m",
            f"{etf}_momentum_6m",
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
        if not (
            pd.api.types.is_number(short_momentum)
            and pd.api.types.is_number(medium_momentum)
        ):
            continue
        available_count += 1
        if float(short_momentum) > 0.0 and float(medium_momentum) > 0.0:
            eligible_count += 1
            scores[etf] = float(medium_momentum)

    breadth = eligible_count / available_count if available_count else 0.0
    if breadth < 0.5:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    selected = sorted(scores, key=scores.get, reverse=True)[:5]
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
