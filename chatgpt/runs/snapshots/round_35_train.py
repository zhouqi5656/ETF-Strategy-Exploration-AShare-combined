"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_breadth_gated_efficiency(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})

    available = []
    positive_paths = 0
    scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        history = prices_until_t[etf].dropna().tail(61)
        if len(history) < 61:
            continue
        available.append(etf)
        if float(history.iloc[-1]) > float(history.iloc[0]):
            positive_paths += 1
        recent_col = f"{etf}_momentum_1m"
        long_col = f"{etf}_momentum_12m"
        downside_col = f"{etf}_downside_volatility_60d"
        for factor_col in (recent_col, long_col, downside_col):
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        recent = row.get(recent_col)
        long_return = row.get(long_col)
        downside = row.get(downside_col)
        if (
            pd.notna(recent) and pd.notna(long_return) and pd.notna(downside)
            and 1.0 + float(recent) > 0.0 and float(downside) > 1e-10
        ):
            skip_month_return = (1.0 + float(long_return)) / (1.0 + float(recent)) - 1.0
            scores[etf] = skip_month_return / float(downside)

    market_breadth = positive_paths / len(available) if available else 0.0
    selected = sorted(scores, key=scores.get, reverse=True)[:5] if market_breadth >= 0.5 else []
    if selected:
        weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
        weights = {etf: weight for etf in selected}
    else:
        weights = {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
