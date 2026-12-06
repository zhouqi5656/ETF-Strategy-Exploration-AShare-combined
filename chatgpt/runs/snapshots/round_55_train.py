"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_lagged_composite_regime_defense(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    timestamp = pd.Timestamp(row["date"])
    period = (timestamp.year, timestamp.month)
    if state.get("period") == period:
        return state.get("weights", {})

    observations = []
    for asset in ETFS:
        if asset not in prices_until_t.columns or pd.isna(row[asset]):
            continue
        history = prices_until_t[asset].dropna()
        if len(history) < 272:
            continue
        factor_columns = (f"{asset}_momentum_3m", f"{asset}_momentum_6m")
        for column in factor_columns:
            if column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {column}")
        fast = row[factor_columns[0]]
        medium = row[factor_columns[1]]
        if pd.isna(fast) or pd.isna(medium):
            continue
        returns = history.pct_change().dropna()
        rolling = returns.rolling(20, min_periods=20).std(ddof=1).shift(1).dropna().tail(252)
        if rolling.empty:
            continue
        current_vol = float(rolling.iloc[-1])
        vol_percentile = float((rolling <= current_vol).mean())
        moving_fast = float(history.tail(20).mean())
        moving_slow = float(history.tail(60).mean())
        recent = history.tail(60)
        dd = float((recent / recent.cummax() - 1.0).min())
        observations.append({
            "asset": asset,
            "fast": float(fast),
            "medium": float(medium),
            "vol_percentile": vol_percentile,
            "ma_up": moving_fast > moving_slow,
            "drawdown": dd,
        })

    if observations:
        median_pressure = pd.Series([x["vol_percentile"] for x in observations]).median()
        offensive = (sum(x["ma_up"] for x in observations) / len(observations) >= 0.6
                     and median_pressure < 0.7)
        if offensive:
            fast_values = pd.Series([x["fast"] for x in observations])
            medium_values = pd.Series([x["medium"] for x in observations])
            fast_rank = fast_values.rank(pct=True, method="average").tolist()
            medium_rank = medium_values.rank(pct=True, method="average").tolist()
            ranked = sorted(
                zip(observations, fast_rank, medium_rank),
                key=lambda item: 0.3 * item[1] + 0.7 * item[2],
                reverse=True,
            )
            count = max(1, int(len(ranked) * 0.2))
            selected = [item[0]["asset"] for item in ranked[:count]]
        else:
            count = max(1, int(len(observations) * 0.5))
            selected = [x["asset"] for x in sorted(observations, key=lambda x: x["drawdown"], reverse=True)[:count]]
    else:
        selected = []

    unit = min(1.0 / len(selected), MAX_SINGLE_POSITION) if selected else 0.0
    weights = {asset: unit for asset in selected}
    state["period"] = period
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
