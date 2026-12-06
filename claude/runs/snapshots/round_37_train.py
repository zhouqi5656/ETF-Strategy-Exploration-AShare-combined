"""Round 37: volatility regime compression (rate of change of volatility),
distinct from R3 (selects on the LEVEL of volatility) and R6/R21/R24/R27/R30
(various risk-weighting schemes on level). Selects assets whose current 20d
vol is most compressed relative to their own 120d historical vol. Monthly
rebalance."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
SHORT_WINDOW = 20
LONG_WINDOW = 120
TOP_N = 10

def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns or pd.isna(current.get(etf)):
            continue
        series = prices_until_t[etf].tail(LONG_WINDOW + 1)
        if series.notna().sum() < LONG_WINDOW * 0.8:
            continue
        rets = series.pct_change(fill_method=None).dropna()
        if len(rets) < LONG_WINDOW * 0.7:
            continue
        short_vol = rets.tail(SHORT_WINDOW).std()
        long_vol = rets.std()
        if pd.notna(short_vol) and pd.notna(long_vol) and long_vol > 0:
            scores[etf] = short_vol / long_vol
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}


def strategy_volatility_compression_monthly(prices_until_t, state):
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
