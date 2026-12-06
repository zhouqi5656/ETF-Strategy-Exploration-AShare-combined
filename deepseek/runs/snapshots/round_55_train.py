"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_slow_state_volatility_scaled_momentum(prices_until_t, state):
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
    if len(benchmark) < 252:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    slow_trend = float(benchmark.iloc[-1]) / float(benchmark.iloc[-253]) - 1.0

    last_row = prices_until_t.iloc[-1]
    momentum_scores = {}
    defensive_scores = {}
    for etf in ETFS:
        momentum_column = f"{etf}_momentum_6m"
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
        defensive_scores[etf] = volatility
        if momentum > 0.0:
            momentum_scores[etf] = momentum / volatility

    if slow_trend > 0.0 and momentum_scores:
        selected = sorted(
            momentum_scores, key=momentum_scores.get, reverse=True
        )[:3]
        state["regime"] = "slow_trend_volatility_scaled_momentum"
    else:
        selected = sorted(
            defensive_scores, key=defensive_scores.get
        )[:5]
        state["regime"] = "slow_trend_defensive_low_volatility"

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
