"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_trend_equal_risk_top5(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    eligible = []
    last_row = prices_until_t.iloc[-1]
    for etf in ETFS:
        momentum_6m_column = f"{etf}_momentum_6m"
        volatility_column = f"{etf}_volatility_20d"
        has_price = etf in last_row.index
        has_momentum_6m = momentum_6m_column in last_row.index
        has_volatility = volatility_column in last_row.index
        factor_presence = (has_momentum_6m, has_volatility)
        if has_price != all(factor_presence):
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"momentum_6m={has_momentum_6m}, volatility_20d={has_volatility}"
            )
        if not has_price:
            continue
        if pd.isna(last_row[etf]):
            continue
        momentum_6m = last_row[momentum_6m_column]
        volatility = last_row[volatility_column]
        if not (
            pd.api.types.is_number(momentum_6m)
            and pd.api.types.is_number(volatility)
        ):
            continue
        if pd.isna(momentum_6m) or pd.isna(volatility):
            continue
        if float(momentum_6m) <= 0.0 or float(volatility) <= 0.0:
            continue
        eligible.append((float(momentum_6m), etf, float(volatility)))

    eligible.sort(reverse=True)
    selected = [(etf, volatility) for _, etf, volatility in eligible[:5]]
    if not selected:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}

    inv_vol = {etf: 1.0 / volatility for etf, volatility in selected}
    total = sum(inv_vol.values())
    weights = {
        etf: min(value / total, MAX_SINGLE_POSITION)
        for etf, value in inv_vol.items()
    }
    total_weight = sum(weights.values())
    weights = {etf: weight / total_weight for etf, weight in weights.items()}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
