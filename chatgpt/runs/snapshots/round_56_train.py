"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_concentrated_defensive_composite(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    date = pd.Timestamp(current["date"])
    month = (date.year, date.month)
    if state.get("month") == month:
        return state.get("portfolio", {})

    records = []
    for asset in ETFS:
        if asset not in prices_until_t.columns or pd.isna(current[asset]):
            continue
        history = prices_until_t[asset].dropna()
        if len(history) < 272:
            continue
        columns = (f"{asset}_momentum_3m", f"{asset}_momentum_6m")
        for column in columns:
            if column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {column}")
        fast = current[columns[0]]
        medium = current[columns[1]]
        if pd.isna(fast) or pd.isna(medium):
            continue
        daily = history.pct_change().dropna()
        vol_path = daily.rolling(20, min_periods=20).std(ddof=1).shift(1).dropna().tail(252)
        if vol_path.empty:
            continue
        vol_state = float((vol_path <= float(vol_path.iloc[-1])).mean())
        trend = history.tail(20).mean() > history.tail(60).mean()
        recent = history.tail(60)
        path_drawdown = float((recent / recent.cummax() - 1.0).min())
        records.append({
            "asset": asset,
            "fast": float(fast),
            "medium": float(medium),
            "vol_state": vol_state,
            "trend": bool(trend),
            "drawdown": path_drawdown,
        })

    if records:
        pressure = pd.Series([item["vol_state"] for item in records]).median()
        attack = (sum(item["trend"] for item in records) / len(records) >= 0.6
                  and pressure < 0.7)
        if attack:
            fast_rank = pd.Series([item["fast"] for item in records]).rank(pct=True, method="average")
            medium_rank = pd.Series([item["medium"] for item in records]).rank(pct=True, method="average")
            order = sorted(
                range(len(records)),
                key=lambda i: 0.3 * fast_rank.iloc[i] + 0.7 * medium_rank.iloc[i],
                reverse=True,
            )
            count = max(1, int(len(records) * 0.2))
            selected = [records[i]["asset"] for i in order[:count]]
        else:
            order = sorted(range(len(records)), key=lambda i: records[i]["drawdown"], reverse=True)
            count = max(1, (len(order) + 2) // 3)
            selected = [records[i]["asset"] for i in order[:count]]
    else:
        selected = []

    unit = min(1.0 / len(selected), MAX_SINGLE_POSITION) if selected else 0.0
    portfolio = {asset: unit for asset in selected}
    state["month"] = month
    state["portfolio"] = portfolio
    return portfolio
# === ALLOWED ZONE END ===
