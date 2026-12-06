"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_long_horizon_breakout_regime(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    signal_date = pd.Timestamp(prices_until_t.iloc[-1]["date"])
    month_key = (signal_date.year, signal_date.month)
    if month_key == state.get("month_key"):
        return state.get("portfolio", {})

    rows = []
    for symbol in ETFS:
        if symbol not in prices_until_t.columns:
            continue
        price = prices_until_t[symbol].dropna()
        if len(price) < 252:
            continue
        factor_names = (
            "momentum_12m",
            "donchian_position_60",
            "ma_ratio_20_60",
            "drawdown_from_high_120d",
        )
        for name in factor_names:
            column = f"{symbol}_{name}"
            if column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {column}")
        row = prices_until_t.iloc[-1]
        values = {name: row.get(f"{symbol}_{name}") for name in factor_names}
        if any(pd.isna(value) for value in values.values()):
            continue
        path = price.tail(60)
        recent_dd = float((path / path.cummax() - 1.0).min())
        rows.append({"symbol": symbol, **{k: float(v) for k, v in values.items()}, "recent_dd": recent_dd})

    table = pd.DataFrame(rows)
    if table.empty:
        portfolio = {}
    else:
        broad_trend = float((table["ma_ratio_20_60"] > 1.0).mean())
        positive_long_momentum = float((table["momentum_12m"] > 0.0).mean())
        attack = broad_trend >= 0.5 and positive_long_momentum >= 0.5
        if attack:
            table["score"] = (
                table["momentum_12m"].rank(pct=True, method="average")
                + table["donchian_position_60"].rank(pct=True, method="average")
            )
            chosen = table.nlargest(3, "score")["symbol"].tolist()
        else:
            chosen = table.nlargest(max(1, (len(table) + 1) // 2), "recent_dd")["symbol"].tolist()
        weight = min(1.0 / len(chosen), MAX_SINGLE_POSITION) if chosen else 0.0
        portfolio = {symbol: weight for symbol in chosen}

    state["month_key"] = month_key
    state["portfolio"] = portfolio
    return portfolio
# === ALLOWED ZONE END ===
