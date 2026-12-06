"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_trend_range_confirmed_top3(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    scores = {}
    last_row = prices_until_t.iloc[-1]
    for etf in ETFS:
        momentum_6m_column = f"{etf}_momentum_6m"
        donchian_column = f"{etf}_donchian_position_60"
        has_price = etf in last_row.index
        has_momentum_6m = momentum_6m_column in last_row.index
        has_donchian = donchian_column in last_row.index
        factor_presence = (has_momentum_6m, has_donchian)
        if has_price != all(factor_presence):
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"momentum_6m={has_momentum_6m}, donchian={has_donchian}"
            )
        if not has_price:
            continue
        if pd.isna(last_row[etf]):
            continue
        momentum_6m = last_row[momentum_6m_column]
        donchian = last_row[donchian_column]
        if not (
            pd.api.types.is_number(momentum_6m)
            and pd.api.types.is_number(donchian)
        ):
            continue
        if pd.isna(momentum_6m) or pd.isna(donchian):
            continue
        if float(momentum_6m) <= 0.0 or float(donchian) <= 0.5:
            continue
        scores[etf] = float(momentum_6m)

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
