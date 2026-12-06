"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_fast_regime_switch_six_month_defensive(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})

    available = []
    positive_paths = 0
    momentum_scores = {}
    defensive_scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        history = prices_until_t[etf].dropna().tail(21)
        if len(history) < 21:
            continue
        available.append(etf)
        if float(history.iloc[-1]) > float(history.iloc[0]):
            positive_paths += 1
        momentum_col = f"{etf}_momentum_6m"
        downside_col = f"{etf}_downside_volatility_60d"
        for factor_col in (momentum_col, downside_col):
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        momentum = row.get(momentum_col)
        downside = row.get(downside_col)
        if pd.notna(momentum):
            momentum_scores[etf] = float(momentum)
        if pd.notna(downside) and float(downside) >= 0.0:
            defensive_scores[etf] = -float(downside)

    breadth = positive_paths / len(available) if available else 0.0
    if breadth > 0.5:
        selected = sorted(momentum_scores, key=momentum_scores.get, reverse=True)[:3]
    else:
        selected = sorted(defensive_scores, key=defensive_scores.get, reverse=True)[:5]

    if selected:
        weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
        weights = {etf: weight for etf in selected}
    else:
        weights = {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
