"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_momentum_attention_rank(prices_until_t, state):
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
        momentum_col = f"{etf}_momentum_12m"
        attention_col = f"{etf}_amount_ratio_5_60"
        for factor_col in (momentum_col, attention_col):
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        momentum = row.get(momentum_col)
        attention = row.get(attention_col)
        if pd.notna(momentum) and pd.notna(attention):
            candidates.append((etf, float(momentum), float(attention)))

    if candidates:
        momentum_rank = pd.Series([item[1] for item in candidates]).rank(
            pct=True, method="average"
        )
        attention_rank = pd.Series([item[2] for item in candidates]).rank(
            pct=True, method="average"
        )
        scores = {
            item[0]: float((momentum_rank.iloc[i] + attention_rank.iloc[i]) / 2.0)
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
