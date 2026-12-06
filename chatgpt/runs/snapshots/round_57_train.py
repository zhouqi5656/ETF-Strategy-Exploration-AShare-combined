"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_confirmed_momentum_regime(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    period = (date.year, date.month)
    if period == state.get("period"):
        return state.get("portfolio", {})

    observations = []
    for asset in ETFS:
        if asset not in prices_until_t.columns or pd.isna(row[asset]):
            continue
        history = prices_until_t[asset].dropna()
        if len(history) < 272:
            continue
        factors = (f"{asset}_momentum_3m", f"{asset}_momentum_6m")
        for factor in factors:
            if factor not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor}")
        fast = row[factors[0]]
        medium = row[factors[1]]
        if pd.isna(fast) or pd.isna(medium):
            continue
        returns = history.pct_change().dropna()
        rolling = returns.rolling(20, min_periods=20).std(ddof=1).shift(1).dropna().tail(252)
        if rolling.empty:
            continue
        pressure = float((rolling <= float(rolling.iloc[-1])).mean())
        recent = history.tail(60)
        observations.append({
            "asset": asset,
            "fast": float(fast),
            "medium": float(medium),
            "trend": bool(history.tail(20).mean() > history.tail(60).mean()),
            "positive_fast": bool(float(fast) > 0.0),
            "pressure": pressure,
            "drawdown": float((recent / recent.cummax() - 1.0).min()),
        })

    if observations:
        trend_fraction = sum(x["trend"] for x in observations) / len(observations)
        fast_fraction = sum(x["positive_fast"] for x in observations) / len(observations)
        median_pressure = pd.Series([x["pressure"] for x in observations]).median()
        attack = trend_fraction >= 0.6 and fast_fraction >= 0.5 and median_pressure < 0.7
        if attack:
            fast_rank = pd.Series([x["fast"] for x in observations]).rank(pct=True, method="average")
            medium_rank = pd.Series([x["medium"] for x in observations]).rank(pct=True, method="average")
            order = sorted(
                range(len(observations)),
                key=lambda i: 0.3 * fast_rank.iloc[i] + 0.7 * medium_rank.iloc[i],
                reverse=True,
            )
            n = max(1, int(len(order) * 0.2))
            selected = [observations[i]["asset"] for i in order[:n]]
        else:
            order = sorted(range(len(observations)), key=lambda i: observations[i]["drawdown"], reverse=True)
            n = max(1, (len(order) + 2) // 3)
            selected = [observations[i]["asset"] for i in order[:n]]
    else:
        selected = []

    unit = min(1.0 / len(selected), MAX_SINGLE_POSITION) if selected else 0.0
    portfolio = {asset: unit for asset in selected}
    state["period"] = period
    state["portfolio"] = portfolio
    return portfolio
# === ALLOWED ZONE END ===
