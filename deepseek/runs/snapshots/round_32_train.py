"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_skip_month_momentum_top5(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    scores = {}
    last_row = prices_until_t.iloc[-1]
    for etf in ETFS:
        momentum_1m_column = f"{etf}_momentum_1m"
        momentum_12m_column = f"{etf}_momentum_12m"
        has_price = etf in last_row.index
        has_momentum_1m = momentum_1m_column in last_row.index
        has_momentum_12m = momentum_12m_column in last_row.index
        if has_price != has_momentum_1m or has_price != has_momentum_12m:
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"momentum_1m={has_momentum_1m}, momentum_12m={has_momentum_12m}"
            )
        if not has_price:
            continue
        if pd.isna(last_row[etf]):
            continue
        momentum_1m = last_row[momentum_1m_column]
        momentum_12m = last_row[momentum_12m_column]
        if not (
            pd.api.types.is_number(momentum_1m)
            and pd.api.types.is_number(momentum_12m)
        ):
            continue
        if pd.isna(momentum_1m) or pd.isna(momentum_12m):
            continue
        if float(momentum_1m) <= -0.99:
            continue
        score = (1.0 + float(momentum_12m)) / (1.0 + float(momentum_1m)) - 1.0
        if score > 0.0:
            scores[etf] = score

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
