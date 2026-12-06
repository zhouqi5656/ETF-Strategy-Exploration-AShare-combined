"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_regime_volatility_percentile_rotation(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})

    regime_rows = []
    momentum_rows = []
    defensive_rows = []
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        history = prices_until_t[etf].dropna()
        if len(history) < 252:
            continue
        ma20 = float(history.tail(20).mean())
        ma60 = float(history.tail(60).mean())
        daily_returns = history.pct_change().dropna()
        rolling_vol = daily_returns.rolling(20).std(ddof=1).dropna()
        if len(rolling_vol) < 252:
            continue
        current_vol = float(rolling_vol.iloc[-1])
        vol_history = rolling_vol.tail(252)
        vol_percentile = float((vol_history <= current_vol).mean())
        regime_rows.append((ma20 > ma60, vol_percentile))

        momentum_cols = [f"{etf}_momentum_3m", f"{etf}_momentum_6m"]
        for factor_col in momentum_cols:
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        short_momentum = row.get(momentum_cols[0])
        medium_momentum = row.get(momentum_cols[1])
        if pd.notna(short_momentum) and pd.notna(medium_momentum):
            momentum_rows.append((etf, float(short_momentum), float(medium_momentum)))

        recent = history.tail(60)
        drawdown = recent / recent.cummax() - 1.0
        if len(drawdown) >= 60 and pd.notna(drawdown.min()):
            defensive_rows.append((etf, float(drawdown.min())))

    if regime_rows:
        trend_breadth = sum(flag for flag, _ in regime_rows) / len(regime_rows)
        median_vol_percentile = float(pd.Series([value for _, value in regime_rows]).median())
    else:
        trend_breadth = 0.0
        median_vol_percentile = 1.0
    attack = trend_breadth >= 0.6 and median_vol_percentile < 0.7

    if attack and momentum_rows:
        short_rank = pd.Series([item[1] for item in momentum_rows]).rank(pct=True, method="average")
        medium_rank = pd.Series([item[2] for item in momentum_rows]).rank(pct=True, method="average")
        scores = {
            item[0]: float(0.3 * short_rank.iloc[i] + 0.7 * medium_rank.iloc[i])
            for i, item in enumerate(momentum_rows)
        }
        count = max(1, (len(scores) + 4) // 5)
        selected = sorted(scores, key=scores.get, reverse=True)[:count]
        total_score = sum(scores[etf] for etf in selected)
        weights = ({etf: min(scores[etf] / total_score, MAX_SINGLE_POSITION) for etf in selected}
                   if total_score > 0.0 else {})
    else:
        defensive_rows.sort(key=lambda item: item[1], reverse=True)
        count = max(1, (len(defensive_rows) + 1) // 2)
        selected = [item[0] for item in defensive_rows[:count]]
        weight = min(1.0 / len(selected), MAX_SINGLE_POSITION) if selected else 0.0
        weights = {etf: weight for etf in selected}

    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
