"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_risk_adjusted_momentum_12m(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    candidates = []
    for etf in ETFS:
        factor_columns = (
            f"{etf}_momentum_12m",
            f"{etf}_volatility_20d",
        )
        price_exists = etf in prices_until_t.columns
        factors_exist = all(
            column in prices_until_t.columns for column in factor_columns
        )
        if price_exists != factors_exist:
            missing = etf if not price_exists else factor_columns
            raise KeyError(f"Missing required columns: {missing}")
        if not price_exists:
            continue
        if pd.isna(prices_until_t[etf].iloc[-1]):
            continue
        momentum = prices_until_t[f"{etf}_momentum_12m"].iloc[-1]
        volatility = prices_until_t[f"{etf}_volatility_20d"].iloc[-1]
        if not (pd.notna(momentum) and pd.notna(volatility)):
            continue
        if not (
            pd.api.types.is_number(momentum)
            and pd.api.types.is_number(volatility)
        ):
            continue
        momentum = float(momentum)
        volatility = float(volatility)
        if momentum > 0.0 and volatility > 0.0:
            candidates.append((momentum / volatility, etf))

    selected = [etf for _, etf in sorted(candidates, reverse=True)[:5]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    weights = {etf: weight for etf in selected}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
