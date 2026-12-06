"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_regime_concentrated_attack_defensive(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})

    regime_rows = []
    momentum_scores = {}
    defensive_rows = []
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        history = prices_until_t[etf].dropna()
        if len(history) < 252:
            continue
        daily_returns = history.pct_change().dropna()
        rolling_vol = daily_returns.rolling(20).std(ddof=1).dropna()
        if len(rolling_vol) < 252:
            continue
        ma20 = float(history.tail(20).mean())
        ma60 = float(history.tail(60).mean())
        current_vol = float(rolling_vol.iloc[-1])
        vol_history = rolling_vol.tail(252)
        vol_percentile = float((vol_history <= current_vol).mean())
        regime_rows.append((ma20 > ma60, vol_percentile))

        momentum_col = f"{etf}_momentum_6m"
        if momentum_col not in prices_until_t.columns:
            raise KeyError(f"required factor missing: {momentum_col}")
        momentum = row.get(momentum_col)
        if pd.notna(momentum):
            momentum_scores[etf] = float(momentum)
        recent = history.tail(60)
        drawdown = recent / recent.cummax() - 1.0
        if pd.notna(drawdown.min()):
            defensive_rows.append((etf, float(drawdown.min())))

    if regime_rows:
        breadth = sum(flag for flag, _ in regime_rows) / len(regime_rows)
        median_vol_percentile = float(pd.Series([value for _, value in regime_rows]).median())
    else:
        breadth = 0.0
        median_vol_percentile = 1.0
    attack = breadth >= 0.6 and median_vol_percentile < 0.7

    if attack:
        selected = sorted(momentum_scores, key=momentum_scores.get, reverse=True)[:3]
    else:
        defensive_rows.sort(key=lambda item: item[1], reverse=True)
        count = max(1, (len(defensive_rows) + 1) // 2)
        selected = [item[0] for item in defensive_rows[:count]]

    if selected:
        weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
        weights = {etf: weight for etf in selected}
    else:
        weights = {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
