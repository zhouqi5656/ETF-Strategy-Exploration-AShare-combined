"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_trend_breadth_momentum_rotation(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    signal_date = pd.Timestamp(prices_until_t.iloc[-1]["date"])
    cycle = (signal_date.year, signal_date.month)
    if state.get("cycle") == cycle:
        return state.get("portfolio", {})

    data = []
    for symbol in ETFS:
        if symbol not in prices_until_t.columns:
            continue
        history = prices_until_t[symbol].dropna()
        if len(history) < 252:
            continue
        for factor in ("momentum_6m", "ma_ratio_20_60"):
            column = f"{symbol}_{factor}"
            if column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {column}")
        latest = prices_until_t.iloc[-1]
        momentum = latest.get(f"{symbol}_momentum_6m")
        ma_ratio = latest.get(f"{symbol}_ma_ratio_20_60")
        if pd.isna(momentum) or pd.isna(ma_ratio):
            continue
        path = history.tail(60)
        drawdown = float((path / path.cummax() - 1.0).min())
        data.append({"symbol": symbol, "momentum": float(momentum), "trend": float(ma_ratio), "drawdown": drawdown})

    table = pd.DataFrame(data)
    if table.empty:
        portfolio = {}
    else:
        attack = float((table["trend"] > 1.0).mean()) >= 0.6
        if attack:
            table["rank"] = table["momentum"].rank(ascending=False, method="first")
            selected = table.nsmallest(3, "rank")["symbol"].tolist()
        else:
            selected = table.nlargest(max(1, (len(table) + 1) // 2), "drawdown")["symbol"].tolist()
        unit = min(1.0 / len(selected), MAX_SINGLE_POSITION) if selected else 0.0
        portfolio = {symbol: unit for symbol in selected}

    state["cycle"] = cycle
    state["portfolio"] = portfolio
    return portfolio
# === ALLOWED ZONE END ===
