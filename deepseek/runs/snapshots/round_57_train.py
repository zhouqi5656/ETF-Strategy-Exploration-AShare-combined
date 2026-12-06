"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_market_trend_elite_momentum_or_low_vol(prices_until_t, state):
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
        momentum_column = f"{etf}_momentum_12m"
        volatility_column = f"{etf}_volatility_20d"
        has_price = etf in last_row.index
        has_factors = (
            momentum_column in last_row.index
            and volatility_column in last_row.index
        )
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

    offensive = [
        item for item in tradable
        if item[1] > 0.0 and item[2] > 0.0
    ]
    if benchmark_trend and len(offensive) >= 3:
        ranked = sorted(offensive, key=lambda item: item[1], reverse=True)[:3]
        scores = [item[1] for item in ranked]
        total_score = sum(scores)
        weights = {
            item[0]: min(item[1] / total_score, MAX_SINGLE_POSITION)
            for item in ranked
        }
        state["regime"] = "market_trend_elite_momentum"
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
