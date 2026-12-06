"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_inverse_volatility_allocation(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    day_key = latest.date()
    if state.get("day_key") == day_key:
        return state["weights"]

    last_row = prices_until_t.iloc[-1]
    inverse_volatility = {}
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
        volatility = last_row[factor_column]
        if pd.isna(volatility) or float(volatility) <= 0.0:
            continue
        inverse_volatility[etf] = 1.0 / float(volatility)

    total = sum(inverse_volatility.values())
    if total <= 0.0:
        state["day_key"] = day_key
        state["weights"] = {}
        return {}
    weights = {
        etf: min(value / total, MAX_SINGLE_POSITION)
        for etf, value in inverse_volatility.items()
    }
    state["day_key"] = day_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
