"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_volatility_compression_breakout_or_defensive(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    benchmark_price_column = "510300"
    benchmark_volatility_column = "510300_volatility_20d"
    has_benchmark_price = benchmark_price_column in prices_until_t.columns
    has_benchmark_volatility = (
        benchmark_volatility_column in prices_until_t.columns
    )
    if has_benchmark_price != has_benchmark_volatility:
        raise KeyError(
            "Benchmark price/factor column mismatch: "
            f"price={has_benchmark_price}, "
            f"volatility_20d={has_benchmark_volatility}"
        )
    benchmark_volatility = prices_until_t[
        benchmark_volatility_column
    ].dropna()
    if len(benchmark_volatility) < 60:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    volatility_compressed = float(benchmark_volatility.iloc[-1]) <= float(
        benchmark_volatility.iloc[-60:].mean()
    )

    last_row = prices_until_t.iloc[-1]
    breakout_scores = {}
    defensive_scores = {}
    for etf in ETFS:
        momentum_3m_column = f"{etf}_momentum_3m"
        donchian_column = f"{etf}_donchian_position_60"
        downside_volatility_column = f"{etf}_downside_volatility_60d"
        has_price = etf in last_row.index
        factor_presence = (
            momentum_3m_column in last_row.index,
            donchian_column in last_row.index,
            downside_volatility_column in last_row.index,
        )
        if has_price != all(factor_presence):
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"momentum_3m={factor_presence[0]}, "
                f"donchian={factor_presence[1]}, "
                f"downside_volatility={factor_presence[2]}"
            )
        if not has_price or pd.isna(last_row[etf]):
            continue
        momentum_3m = last_row[momentum_3m_column]
        donchian = last_row[donchian_column]
        downside_volatility = last_row[downside_volatility_column]
        numeric_values = (momentum_3m, donchian, downside_volatility)
        if not all(pd.api.types.is_number(value) for value in numeric_values):
            continue
        if any(pd.isna(value) for value in numeric_values):
            continue
        if float(momentum_3m) > 0.0 and float(donchian) > 0.5:
            breakout_scores[etf] = float(donchian)
        if float(downside_volatility) > 0.0:
            defensive_scores[etf] = float(downside_volatility)

    if volatility_compressed:
        selected = sorted(
            breakout_scores, key=breakout_scores.get, reverse=True
        )[:5]
        state["regime"] = "volatility_compression_breakout"
    else:
        selected = sorted(defensive_scores, key=defensive_scores.get)[:5]
        state["regime"] = "volatility_expansion_defensive"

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
