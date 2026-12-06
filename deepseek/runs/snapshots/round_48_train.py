"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_term_spread_persistence_top5(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    scores = {}
    last_row = prices_until_t.iloc[-1]
    for etf in ETFS:
        momentum_3m_column = f"{etf}_momentum_3m"
        momentum_6m_column = f"{etf}_momentum_6m"
        momentum_12m_column = f"{etf}_momentum_12m"
        has_price = etf in last_row.index
        factor_presence = (
            momentum_3m_column in last_row.index,
            momentum_6m_column in last_row.index,
            momentum_12m_column in last_row.index,
        )
        if has_price != all(factor_presence):
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"momentum_3m={factor_presence[0]}, "
                f"momentum_6m={factor_presence[1]}, "
                f"momentum_12m={factor_presence[2]}"
            )
        if not has_price or pd.isna(last_row[etf]):
            continue
        momentum_3m = last_row[momentum_3m_column]
        momentum_6m = last_row[momentum_6m_column]
        momentum_12m = last_row[momentum_12m_column]
        values = (momentum_3m, momentum_6m, momentum_12m)
        if not all(pd.api.types.is_number(value) for value in values):
            continue
        if any(pd.isna(value) for value in values):
            continue
        if (
            float(momentum_3m) <= -1.0
            or float(momentum_6m) <= 0.0
            or float(momentum_12m) <= -1.0
        ):
            continue
        term_spread = (
            (1.0 + float(momentum_12m))
            / (1.0 + float(momentum_3m))
            - 1.0
        )
        if term_spread > 0.0:
            scores[etf] = term_spread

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
