"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_static_low_volatility_top5(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    last_row = prices_until_t.iloc[-1]
    volatility = {}
    for etf in ETFS:
        factor_column = f"{etf}_volatility_20d"
        has_price = etf in last_row.index
        has_factor = factor_column in last_row.index
        if has_price != has_factor:
            raise KeyError(
                f"Price/factor column mismatch for {etf}: "
                f"price={has_price}, volatility_20d={has_factor}"
            )
        if not has_price or pd.isna(last_row[etf]):
            continue
        value = last_row[factor_column]
        if pd.isna(value):
            continue
        volatility[etf] = float(value)

    selected = sorted(volatility, key=volatility.get)[:5]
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
