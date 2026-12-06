"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_momentum_near_high_rank(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})

    candidates = []
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        recent_col = f"{etf}_momentum_1m"
        long_col = f"{etf}_momentum_12m"
        high_col = f"{etf}_drawdown_from_high_120d"
        for factor_col in (recent_col, long_col, high_col):
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        recent = row.get(recent_col)
        long_return = row.get(long_col)
        high_distance = row.get(high_col)
        if (
            pd.notna(recent) and pd.notna(long_return) and pd.notna(high_distance)
            and 1.0 + float(recent) > 0.0
        ):
            skip_month_return = (1.0 + float(long_return)) / (1.0 + float(recent)) - 1.0
            candidates.append((etf, skip_month_return, float(high_distance)))

    if candidates:
        return_rank = pd.Series([item[1] for item in candidates]).rank(pct=True, method="average")
        high_rank = pd.Series([item[2] for item in candidates]).rank(pct=True, method="average")
        scores = {
            item[0]: float(return_rank.iloc[i] * high_rank.iloc[i])
            for i, item in enumerate(candidates)
        }
        selected = sorted(scores, key=scores.get, reverse=True)[:5]
    else:
        selected = []
    if selected:
        weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
        weights = {etf: weight for etf in selected}
    else:
        weights = {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
