"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_low_correlation_risk_rotation(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    signal = pd.Timestamp(prices_until_t.iloc[-1]["date"])
    month_id = (signal.year, signal.month)
    if state.get("month_id") == month_id:
        return state.get("portfolio", {})

    rows = []
    for symbol in ETFS:
        if symbol not in prices_until_t.columns:
            continue
        price_history = prices_until_t[symbol].dropna()
        if len(price_history) < 252:
            continue
        factors = ("correlation_to_market_60d", "downside_volatility_60d", "volatility_20d", "momentum_1m")
        for factor in factors:
            column = f"{symbol}_{factor}"
            if column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {column}")
        last = prices_until_t.iloc[-1]
        values = {factor: last.get(f"{symbol}_{factor}") for factor in factors}
        if any(pd.isna(value) for value in values.values()):
            continue
        rows.append({"symbol": symbol, **{key: float(value) for key, value in values.items()}})

    table = pd.DataFrame(rows)
    if table.empty:
        portfolio = {}
    else:
        table["independence"] = (-table["correlation_to_market_60d"]).rank(pct=True, method="average")
        table["downside_quality"] = (-table["downside_volatility_60d"]).rank(pct=True, method="average")
        table["selection_score"] = 0.6 * table["independence"] + 0.4 * table["downside_quality"]
        count = max(1, (len(table) + 4) // 5)
        chosen = table.nlargest(count, "selection_score")["symbol"].tolist()
        unit = min(1.0 / len(chosen), MAX_SINGLE_POSITION)
        portfolio = {symbol: unit for symbol in chosen}

    state["month_id"] = month_id
    state["portfolio"] = portfolio
    return portfolio
# === ALLOWED ZONE END ===
