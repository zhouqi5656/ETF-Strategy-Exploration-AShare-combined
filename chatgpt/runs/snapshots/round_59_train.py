"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_magnitude_momentum_regime(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    date = pd.Timestamp(current["date"])
    key = (date.year, date.month)
    if state.get("key") == key:
        return state.get("weights", {})

    rows = []
    for asset in ETFS:
        if asset not in prices_until_t.columns or pd.isna(current[asset]):
            continue
        history = prices_until_t[asset].dropna()
        if len(history) < 272:
            continue
        required = (f"{asset}_momentum_3m", f"{asset}_momentum_6m")
        for column in required:
            if column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {column}")
        fast = current[required[0]]
        medium = current[required[1]]
        if pd.isna(fast) or pd.isna(medium):
            continue
        returns = history.pct_change().dropna()
        vol_path = returns.rolling(20, min_periods=20).std(ddof=1).shift(1).dropna().tail(252)
        if vol_path.empty:
            continue
        recent = history.tail(60)
        rows.append({
            "asset": asset,
            "fast": float(fast),
            "medium": float(medium),
            "pressure": float((vol_path <= float(vol_path.iloc[-1])).mean()),
            "trend": bool(history.tail(20).mean() > history.tail(60).mean()),
            "drawdown": float((recent / recent.cummax() - 1.0).min()),
        })

    if rows:
        trend_share = sum(item["trend"] for item in rows) / len(rows)
        pressure = pd.Series([item["pressure"] for item in rows]).median()
        attack = trend_share >= 0.6 and pressure < 0.7
        if attack:
            for item in rows:
                item["score"] = 0.3 * item["fast"] + 0.7 * item["medium"]
            rows.sort(key=lambda item: item["score"], reverse=True)
            count = max(1, int(len(rows) * 0.2))
            selected = [item["asset"] for item in rows[:count]]
        else:
            rows.sort(key=lambda item: item["drawdown"], reverse=True)
            count = max(1, (len(rows) + 2) // 3)
            selected = [item["asset"] for item in rows[:count]]
    else:
        selected = []

    unit = min(1.0 / len(selected), MAX_SINGLE_POSITION) if selected else 0.0
    weights = {asset: unit for asset in selected}
    state["key"] = key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
