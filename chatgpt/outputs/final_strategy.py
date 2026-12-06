"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_fast_medium_momentum_regime(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    last = prices_until_t.iloc[-1]
    date = pd.Timestamp(last["date"])
    month = (date.year, date.month)
    if state.get("month") == month:
        return state.get("portfolio", {})

    rows = []
    for symbol in ETFS:
        if symbol not in prices_until_t.columns or pd.isna(last[symbol]):
            continue
        prices = prices_until_t[symbol].dropna()
        if len(prices) < 272:
            continue
        columns = (f"{symbol}_momentum_1m", f"{symbol}_momentum_6m")
        for column in columns:
            if column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {column}")
        fast, medium = last[columns[0]], last[columns[1]]
        if pd.isna(fast) or pd.isna(medium):
            continue
        returns = prices.pct_change().dropna()
        vol_series = returns.rolling(20, min_periods=20).std(ddof=1).shift(1).dropna().tail(252)
        if vol_series.empty:
            continue
        vol_percentile = float((vol_series <= float(vol_series.iloc[-1])).mean())
        recent = prices.tail(60)
        rows.append({
            "symbol": symbol,
            "fast": float(fast),
            "medium": float(medium),
            "trend": bool(prices.tail(20).mean() > prices.tail(60).mean()),
            "vol_percentile": vol_percentile,
            "drawdown": float((recent / recent.cummax() - 1.0).min()),
        })

    if rows:
        trend_share = sum(x["trend"] for x in rows) / len(rows)
        pressure = pd.Series([x["vol_percentile"] for x in rows]).median()
        attack = trend_share >= 0.6 and pressure < 0.7
        if attack:
            fast_rank = pd.Series([x["fast"] for x in rows]).rank(pct=True, method="average")
            medium_rank = pd.Series([x["medium"] for x in rows]).rank(pct=True, method="average")
            ranked = sorted(
                range(len(rows)),
                key=lambda i: 0.3 * fast_rank.iloc[i] + 0.7 * medium_rank.iloc[i],
                reverse=True,
            )
            count = max(1, int(len(ranked) * 0.2))
            selected = [rows[i]["symbol"] for i in ranked[:count]]
        else:
            ranked = sorted(range(len(rows)), key=lambda i: rows[i]["drawdown"], reverse=True)
            count = max(1, (len(ranked) + 2) // 3)
            selected = [rows[i]["symbol"] for i in ranked[:count]]
    else:
        selected = []

    unit = min(1.0 / len(selected), MAX_SINGLE_POSITION) if selected else 0.0
    portfolio = {symbol: unit for symbol in selected}
    state["month"] = month
    state["portfolio"] = portfolio
    return portfolio
# === ALLOWED ZONE END ===
