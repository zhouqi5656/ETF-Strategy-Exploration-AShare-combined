"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_market_state_acceleration_or_low_vol(prices_until_t, state):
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
    if len(benchmark) < 200:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    benchmark_trend = float(benchmark.iloc[-1]) > float(
        benchmark.iloc[-200:].mean()
    )

    last_row = prices_until_t.iloc[-1]
    acceleration = {}
    low_volatility = {}
    for etf in ETFS:
        momentum_3m_column = f"{etf}_momentum_3m"
        momentum_column = f"{etf}_momentum_6m"
        momentum_12m_column = f"{etf}_momentum_12m"
        volatility_column = f"{etf}_volatility_20d"
        factor_columns = (
            momentum_3m_column,
            momentum_column,
            momentum_12m_column,
            volatility_column,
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
        momentum_3m = last_row[momentum_3m_column]
        momentum = last_row[momentum_column]
        momentum_12m = last_row[momentum_12m_column]
        volatility = last_row[volatility_column]
        values = (momentum_3m, momentum, momentum_12m, volatility)
        if any(pd.isna(value) for value in values):
            continue
        momentum_3m = float(momentum_3m)
        momentum = float(momentum)
        momentum_12m = float(momentum_12m)
        volatility = float(volatility)
        if volatility <= 0.0:
            continue
        low_volatility[etf] = volatility
        if momentum_3m > 0.0 and momentum > 0.0 and momentum_12m > 0.0:
            value = (1.0 + momentum_12m) / (1.0 + momentum) ** 2.0 - 1.0
            if value > 0.0:
                acceleration[etf] = value

    if benchmark_trend and acceleration:
        selected = sorted(
            acceleration, key=acceleration.get, reverse=True
        )[:3]
        state["regime"] = "bull_trend_acceleration"
    else:
        selected = sorted(
            low_volatility, key=low_volatility.get
        )[:5]
        state["regime"] = "defensive_low_volatility"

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
