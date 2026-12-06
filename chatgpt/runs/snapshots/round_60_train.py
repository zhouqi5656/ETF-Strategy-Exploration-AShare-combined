"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_final_concentrated_momentum_regime(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    date = pd.Timestamp(current["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("portfolio", {})

    observations = []
    for asset in ETFS:
        if asset not in prices_until_t.columns or pd.isna(current[asset]):
            continue
        history = prices_until_t[asset].dropna()
        if len(history) < 272:
            continue
        factor_columns = (f"{asset}_momentum_3m", f"{asset}_momentum_6m")
        for column in factor_columns:
            if column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {column}")
        fast = current[factor_columns[0]]
        medium = current[factor_columns[1]]
        if pd.isna(fast) or pd.isna(medium):
            continue
        returns = history.pct_change().dropna()
        vol_path = returns.rolling(20, min_periods=20).std(ddof=1).shift(1).dropna().tail(252)
        if vol_path.empty:
            continue
        recent = history.tail(60)
        observations.append({
            "asset": asset,
            "fast": float(fast),
            "medium": float(medium),
            "trend": bool(history.tail(20).mean() > history.tail(60).mean()),
            "vol_state": float((vol_path <= float(vol_path.iloc[-1])).mean()),
            "drawdown": float((recent / recent.cummax() - 1.0).min()),
        })

    if observations:
        trend_share = sum(x["trend"] for x in observations) / len(observations)
        median_vol_state = pd.Series([x["vol_state"] for x in observations]).median()
        attack = trend_share >= 0.6 and median_vol_state < 0.7
        if attack:
            for item in observations:
                item["score"] = 0.3 * item["fast"] + 0.7 * item["medium"]
            observations.sort(key=lambda item: item["score"], reverse=True)
            selected = [item["asset"] for item in observations[:max(1, min(3, len(observations)))]]
        else:
            observations.sort(key=lambda item: item["drawdown"], reverse=True)
            selected = [item["asset"] for item in observations[:max(1, (len(observations) + 2) // 3)]]
    else:
        selected = []

    unit = min(1.0 / len(selected), MAX_SINGLE_POSITION) if selected else 0.0
    portfolio = {asset: unit for asset in selected}
    state["month_key"] = month_key
    state["portfolio"] = portfolio
    return portfolio
# === ALLOWED ZONE END ===
