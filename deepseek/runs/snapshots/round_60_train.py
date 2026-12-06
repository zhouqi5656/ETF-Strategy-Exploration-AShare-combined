"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_core_satellite_momentum_or_low_vol(prices_until_t, state):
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
    tradable = []
    for etf in ETFS:
        momentum_column = f"{etf}_momentum_6m"
        volatility_column = f"{etf}_volatility_20d"
        factor_columns = (
            momentum_column,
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
        momentum = last_row[momentum_column]
        volatility = last_row[volatility_column]
        if pd.isna(momentum) or pd.isna(volatility):
            continue
        momentum = float(momentum)
        volatility = float(volatility)
        if volatility <= 0.0:
            continue
        tradable.append((etf, momentum, volatility))

    positive_share = (
        sum(item[1] > 0.0 for item in tradable) / len(tradable)
        if tradable
        else 0.0
    )
    breadth_risk_on = benchmark_trend and positive_share >= 0.5
    offensive = [item for item in tradable if item[1] > 0.0]
    if breadth_risk_on and offensive:
        ranked = sorted(offensive, key=lambda item: item[1], reverse=True)
        core = [item[0] for item in ranked[:5]]
        satellite = [item[0] for item in ranked[:3]]
        core_weight = min(0.6 / len(core), MAX_SINGLE_POSITION)
        satellite_weight = min(0.4 / len(satellite), MAX_SINGLE_POSITION)
        weights = {etf: core_weight for etf in core}
        for etf in satellite:
            weights[etf] += satellite_weight
        state["regime"] = "breadth_core_satellite_momentum"
    else:
        weights = {
            item[0]: min(1.0 / 5, MAX_SINGLE_POSITION)
            for item in sorted(tradable, key=lambda item: item[2])[:5]
        }
        state["regime"] = "low_volatility_defense"

    if not weights:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
