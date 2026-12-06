"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_benchmark_trend_equal_weight(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    last_row = prices_until_t.iloc[-1]
    price_columns = []
    for etf in ETFS:
        if etf in last_row.index:
            price_columns.append(etf)
    benchmark_column = "510300"
    if benchmark_column not in prices_until_t.columns:
        raise KeyError(f"Missing benchmark proxy column {benchmark_column}")
    if not price_columns:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}

    benchmark = prices_until_t[benchmark_column].dropna()
    exposure = 0.5
    if len(benchmark) > 252:
        benchmark_return = benchmark.iloc[-1] / benchmark.iloc[-253] - 1.0
        if benchmark_return > 0.0:
            exposure = 1.0

    weight = min(exposure / len(price_columns), MAX_SINGLE_POSITION)
    weights = {
        etf: weight
        for etf in price_columns
        if pd.notna(last_row[etf])
    }
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
