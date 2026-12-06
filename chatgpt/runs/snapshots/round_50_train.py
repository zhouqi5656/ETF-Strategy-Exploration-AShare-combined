"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_dual_horizon_drawdown_switch(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current_date = pd.Timestamp(prices_until_t.iloc[-1]["date"])
    month = (current_date.year, current_date.month)
    if month == state.get("month"):
        return state.get("portfolio", {})

    observations = []
    for symbol in ETFS:
        if symbol not in prices_until_t.columns:
            continue
        prices = prices_until_t[symbol].dropna()
        if len(prices) < 252:
            continue
        factors = ("momentum_12m", "momentum_6m", "ma_ratio_20_60", "drawdown_from_high_120d")
        for factor in factors:
            column = f"{symbol}_{factor}"
            if column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {column}")
        latest = prices_until_t.iloc[-1]
        values = {factor: latest.get(f"{symbol}_{factor}") for factor in factors}
        if any(pd.isna(value) for value in values.values()):
            continue
        observations.append({"symbol": symbol, **{key: float(value) for key, value in values.items()}})

    table = pd.DataFrame(observations)
    if table.empty:
        portfolio = {}
    else:
        trend_breadth = float((table["ma_ratio_20_60"] > 1.0).mean())
        medium_breadth = float((table["momentum_6m"] > 0.0).mean())
        attack = trend_breadth >= 0.6 and medium_breadth >= 0.5
        if attack:
            table["strength"] = (
                table["momentum_12m"].rank(pct=True, method="average")
                + table["momentum_6m"].rank(pct=True, method="average")
            )
            chosen = table.nlargest(3, "strength")["symbol"].tolist()
        else:
            chosen = table.nlargest(max(1, (len(table) + 1) // 2), "drawdown_from_high_120d")["symbol"].tolist()
        weight = min(1.0 / len(chosen), MAX_SINGLE_POSITION) if chosen else 0.0
        portfolio = {symbol: weight for symbol in chosen}

    state["month"] = month
    state["portfolio"] = portfolio
    return portfolio
# === ALLOWED ZONE END ===
