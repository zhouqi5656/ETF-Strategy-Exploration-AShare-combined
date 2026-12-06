"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_bull_risk_adjusted_momentum_or_defensive(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    benchmark_column = "510300"
    if benchmark_column not in prices_until_t.columns:
        raise KeyError(f"Missing benchmark proxy price column {benchmark_column}")
    benchmark = prices_until_t[benchmark_column].dropna()
    if len(benchmark) < 253:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    benchmark_12m = (
        float(benchmark.iloc[-1]) / float(benchmark.iloc[-253]) - 1.0
    )
    is_bull = benchmark_12m > 0.0

    last_row = prices_until_t.iloc[-1]
    risk_adjusted_momentum = {}
    low_volatility = {}
    for etf in ETFS:
        momentum_6m_column = f"{etf}_momentum_6m"
        momentum_12m_column = f"{etf}_momentum_12m"
        volatility_column = f"{etf}_volatility_20d"
        has_price = etf in last_row.index
        factor_presence = (
            momentum_6m_column in last_row.index,
            momentum_12m_column in last_row.index,
            volatility_column in last_row.index,
        )
        if has_price != all(factor_presence):
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"momentum_6m={factor_presence[0]}, "
                f"momentum_12m={factor_presence[1]}, "
                f"volatility_20d={factor_presence[2]}"
            )
        if not has_price or pd.isna(last_row[etf]):
            continue
        momentum_6m = last_row[momentum_6m_column]
        momentum_12m = last_row[momentum_12m_column]
        volatility = last_row[volatility_column]
        values = (momentum_6m, momentum_12m, volatility)
        if not all(pd.api.types.is_number(value) for value in values):
            continue
        if any(pd.isna(value) for value in values):
            continue
        if float(volatility) <= 0.0:
            continue
        low_volatility[etf] = float(volatility)
        if float(momentum_6m) > 0.0 and float(momentum_12m) > 0.0:
            risk_adjusted_momentum[etf] = (
                float(momentum_6m) / float(volatility)
            )

    if is_bull:
        selected = sorted(
            risk_adjusted_momentum,
            key=risk_adjusted_momentum.get,
            reverse=True,
        )[:3]
        state["regime"] = "bull_risk_adjusted_momentum"
    else:
        selected = sorted(low_volatility, key=low_volatility.get)[:5]
        state["regime"] = "non_bull_low_volatility"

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
