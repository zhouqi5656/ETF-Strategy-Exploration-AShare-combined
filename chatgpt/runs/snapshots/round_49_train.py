"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_long_horizon_momentum_switch(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    date = pd.Timestamp(prices_until_t.iloc[-1]["date"])
    period = (date.year, date.month)
    if state.get("period") == period:
        return state.get("portfolio", {})

    records = []
    for symbol in ETFS:
        if symbol not in prices_until_t.columns:
            continue
        history = prices_until_t[symbol].dropna()
        if len(history) < 252:
            continue
        needed = ("momentum_12m", "momentum_6m", "drawdown_from_high_120d")
        for factor in needed:
            column = f"{symbol}_{factor}"
            if column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {column}")
        latest = prices_until_t.iloc[-1]
        values = [latest.get(f"{symbol}_{factor}") for factor in needed]
        if any(pd.isna(value) for value in values):
            continue
        trailing = history.tail(60)
        local_dd = float((trailing / trailing.cummax() - 1.0).min())
        records.append({
            "symbol": symbol,
            "m12": float(values[0]),
            "m6": float(values[1]),
            "dd120": float(values[2]),
            "local_dd": local_dd,
        })

    table = pd.DataFrame.from_records(records)
    if table.empty:
        portfolio = {}
    else:
        long_breadth = float((table["m12"] > 0.0).mean())
        confirmation = float((table["m6"] > 0.0).mean())
        if long_breadth >= 0.5 and confirmation >= 0.5:
            table["conviction"] = table["m12"].rank(method="first", ascending=False)
            chosen = table.nsmallest(3, "conviction")["symbol"].tolist()
        else:
            chosen = table.nlargest(max(1, (len(table) + 1) // 2), "local_dd")["symbol"].tolist()
        unit = min(1.0 / len(chosen), MAX_SINGLE_POSITION) if chosen else 0.0
        portfolio = {symbol: unit for symbol in chosen}

    state["period"] = period
    state["portfolio"] = portfolio
    return portfolio
# === ALLOWED ZONE END ===
