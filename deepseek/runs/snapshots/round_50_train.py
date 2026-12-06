"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_trend_risk_adjusted_momentum_or_low_vol(prices_until_t, state):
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
    risk_adjusted_momentum = {}
    low_volatility = {}
    for etf in ETFS:
        momentum_column = f"{etf}_momentum_6m"
        volatility_column = f"{etf}_volatility_20d"
        has_price = etf in last_row.index and pd.notna(last_row[etf])
        has_columns = (
            momentum_column in last_row.index
            and volatility_column in last_row.index
        )
        if (etf in last_row.index) != has_columns:
            raise KeyError(
                f"Price/factor column mismatch for {etf}: "
                f"price_present={etf in last_row.index}, "
                f"momentum_6m_present={momentum_column in last_row.index}, "
                f"volatility_20d_present={volatility_column in last_row.index}"
            )
        if not has_price:
            continue
        momentum = last_row[momentum_column]
        volatility = last_row[volatility_column]
        if pd.isna(momentum) or pd.isna(volatility):
            continue
        momentum = float(momentum)
        volatility = float(volatility)
        if volatility <= 0.0:
            continue
        low_volatility[etf] = volatility
        if momentum > 0.0:
            risk_adjusted_momentum[etf] = momentum / volatility

    if is_bull:
        selected = sorted(
            risk_adjusted_momentum,
            key=risk_adjusted_momentum.get,
            reverse=True,
        )[:3]
        state["regime"] = "trend_risk_adjusted_momentum"
    else:
        selected = sorted(low_volatility, key=low_volatility.get)[:5]
        state["regime"] = "below_trend_low_volatility"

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
