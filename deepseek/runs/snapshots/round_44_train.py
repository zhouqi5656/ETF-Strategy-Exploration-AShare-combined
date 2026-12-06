"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_breadth_momentum_or_low_vol(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    last_row = prices_until_t.iloc[-1]
    tradable = []
    for etf in ETFS:
        factor_columns = (
            f"{etf}_momentum_3m",
            f"{etf}_momentum_6m",
            f"{etf}_momentum_12m",
            f"{etf}_volatility_20d",
        )
        has_price = etf in last_row.index
        has_factors = all(column in last_row.index for column in factor_columns)
        if has_price != has_factors:
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"factors={has_factors}"
            )
        if not has_price or pd.isna(last_row[etf]):
            continue
        values = tuple(last_row[column] for column in factor_columns)
        if any(pd.isna(value) for value in values):
            continue
        tradable.append((etf,) + tuple(float(value) for value in values))

    if not tradable:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}

    long_momentum = sorted(item[3] for item in tradable)
    middle = len(long_momentum) // 2
    if len(long_momentum) % 2:
        median_momentum = long_momentum[middle]
    else:
        median_momentum = 0.5 * (
            long_momentum[middle - 1] + long_momentum[middle]
        )

    if median_momentum > 0.0:
        eligible = [
            item for item in tradable
            if item[1] > 0.0 and item[2] > 0.0
        ]
        selected = [
            item[0]
            for item in sorted(eligible, key=lambda item: item[2], reverse=True)[:3]
        ]
        state["regime"] = "momentum"
    else:
        selected = [
            item[0] for item in sorted(tradable, key=lambda item: item[4])[:5]
        ]
        state["regime"] = "defensive"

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
