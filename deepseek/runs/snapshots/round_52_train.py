"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_trend_confirmed_momentum_with_defensive_blend(prices_until_t, state):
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
    is_bull = float(benchmark.iloc[-1]) > float(benchmark.iloc[-200:].mean())

    last_row = prices_until_t.iloc[-1]
    offensive = {}
    defensive = {}
    for etf in ETFS:
        momentum_column = f"{etf}_momentum_6m"
        volatility_column = f"{etf}_volatility_20d"
        required_columns = (etf, momentum_column, volatility_column)
        presence = tuple(column in last_row.index for column in required_columns)
        if any(presence) and not all(presence):
            raise KeyError(
                f"Incomplete columns for {etf}: price={presence[0]}, "
                f"momentum_6m={presence[1]}, volatility_20d={presence[2]}"
            )
        if not all(presence) or pd.isna(last_row[etf]):
            continue
        momentum = last_row[momentum_column]
        volatility = last_row[volatility_column]
        if pd.isna(momentum) or pd.isna(volatility):
            continue
        momentum = float(momentum)
        volatility = float(volatility)
        if volatility <= 0.0:
            continue
        defensive[etf] = volatility
        if momentum > 0.0:
            offensive[etf] = momentum

    if is_bull:
        selected = sorted(offensive, key=offensive.get, reverse=True)[:3]
        weights = {etf: 0.80 / len(selected) for etf in selected} if selected else {}
        available = sorted(defensive, key=defensive.get)
        safe_assets = [etf for etf in available if etf not in selected][:2]
        if not safe_assets:
            safe_assets = available[:2]
        safe_weight = 0.20 / len(safe_assets) if safe_assets else 0.0
        for etf in safe_assets:
            weights[etf] = weights.get(etf, 0.0) + safe_weight
        state["regime"] = "bull_momentum_with_volatility_buffer"
    else:
        selected = sorted(defensive, key=defensive.get)[:5]
        weights = {etf: 1.0 / len(selected) for etf in selected} if selected else {}
        state["regime"] = "defensive_low_volatility"

    if not weights:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
