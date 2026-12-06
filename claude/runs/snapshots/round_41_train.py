"""Round 41 (mandatory directional explore): return distribution skewness
selection -- a third-moment distributional signal, materially different from
all prior first-moment (momentum/reversal/mean-reversion) and second-moment
(volatility/covariance) mechanisms tested in R1-R40. Monthly rebalance."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
LOOKBACK = 120
TOP_N = 10

def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns or pd.isna(current.get(etf)):
            continue
        series = prices_until_t[etf].tail(LOOKBACK + 1)
        if series.notna().sum() < LOOKBACK * 0.8:
            continue
        rets = series.pct_change(fill_method=None).dropna()
        if len(rets) < LOOKBACK * 0.7:
            continue
        skew = rets.skew()
        if pd.notna(skew):
            scores[etf] = skew
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}


def strategy_positive_skew_selection_monthly(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    signal_date = current.get("date")
    month_key = None
    if pd.notna(signal_date):
        ts = pd.Timestamp(signal_date)
        month_key = (ts.year, ts.month)

    last_month = state.get("_rebalance_month")
    if month_key is not None and month_key != last_month:
        new_weights = _compute_target_weights(prices_until_t)
        state["_rebalance_month"] = month_key
        state["_target_weights"] = new_weights
        return new_weights

    return state.get("_target_weights", {})
# === ALLOWED ZONE END ===
