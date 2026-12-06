"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_concentrated_positive_momentum_6m(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    scores = {}
    last_row = prices_until_t.iloc[-1]
    for etf in ETFS:
        factor_col = f"{etf}_momentum_6m"
        has_price = etf in last_row.index
        has_factor = factor_col in last_row.index
        if has_price != has_factor:
            raise KeyError(
                f"Price/factor column mismatch for {etf}: "
                f"price={has_price}, factor={has_factor}"
            )
        if not has_price:
            continue
        if pd.isna(last_row[etf]):
            continue
        momentum = last_row[factor_col]
        if not pd.api.types.is_number(momentum):
            continue
        if float(momentum) > 0.0:
            scores[etf] = float(momentum)

    selected = sorted(scores, key=scores.get, reverse=True)[:3]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), 1.0 / 3.0, MAX_SINGLE_POSITION)
    weights = {etf: weight for etf in selected}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
