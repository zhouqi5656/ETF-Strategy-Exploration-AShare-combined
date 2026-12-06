"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_donchian_trend(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    candidates = []
    for etf in ETFS:
        price_col = etf
        factor_col = f"{etf}_donchian_position_60"
        price_exists = price_col in prices_until_t.columns
        factor_exists = factor_col in prices_until_t.columns
        if price_exists != factor_exists:
            missing = price_col if not price_exists else factor_col
            raise KeyError(f"Missing required column: {missing}")
        if not price_exists:
            continue
        if pd.isna(prices_until_t[price_col].iloc[-1]):
            continue
        factor_value = prices_until_t[factor_col].iloc[-1]
        if pd.notna(factor_value) and pd.api.types.is_number(factor_value):
            candidates.append((float(factor_value), etf))

    selected = [etf for _, etf in sorted(candidates, reverse=True)[:5]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    weights = {etf: weight for etf in selected}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
