"""Round 44: breadth-gated risk-on/risk-off rotation, monthly rebalance.
Regime = share of tradable ETFs with positive 6m momentum (R11 breadth).
Risk-on  (breadth >= 0.5): Top5 by 12m momentum (R2 signal).
Risk-off (breadth <  0.5): Top5 by lowest 20d volatility (R3 signal).
No ETF code is named; the defensive set is chosen by the volatility formula."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
BREADTH_THRESHOLD = 0.5
TOP_N = 5


def _factor_values(prices_until_t, current, factor):
    values = {}
    for etf in ETFS:
        col = f"{etf}_{factor}"
        if etf not in prices_until_t.columns or col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        val = current.get(col)
        if pd.notna(price_val) and pd.notna(val):
            values[etf] = float(val)
    return values


def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
    mom6 = _factor_values(prices_until_t, current, "momentum_6m")
    if not mom6:
        return {}
    breadth = sum(1 for v in mom6.values() if v > 0) / len(mom6)

    if breadth >= BREADTH_THRESHOLD:
        scores = _factor_values(prices_until_t, current, "momentum_12m")
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    else:
        scores = _factor_values(prices_until_t, current, "volatility_20d")
        ranked = sorted(((e, v) for e, v in scores.items() if v > 0), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:TOP_N]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}


def strategy_breadth_risk_on_off_monthly(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    signal_date = current.get("date")
    month_key = None
    if pd.notna(signal_date):
        ts = pd.Timestamp(signal_date)
        month_key = (ts.year, ts.month)

    if month_key is not None and month_key != state.get("_rebalance_month"):
        new_weights = _compute_target_weights(prices_until_t)
        state["_rebalance_month"] = month_key
        state["_target_weights"] = new_weights
        return new_weights

    return state.get("_target_weights", {})
# === ALLOWED ZONE END ===
