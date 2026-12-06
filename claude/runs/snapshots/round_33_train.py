"""Round 33: mean reversion to the 252-day moving average (long-run average
anchor), distinct from R12 (deviation from the 120-day peak/high) and R4/R14
(short/medium reversal on raw trailing returns). From this round onward,
rebalancing is monthly: target weights are recomputed only on the first
trading day of each calendar month and held fixed in between, via state."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
MA_WINDOW = 252
TOP_N = 10

def _compute_target_weights(prices_until_t):
    if len(prices_until_t) < MA_WINDOW:
        return {}
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns or pd.isna(current.get(etf)):
            continue
        series = prices_until_t[etf].tail(MA_WINDOW)
        if series.notna().sum() < MA_WINDOW * 0.9:
            continue
        long_ma = series.mean()
        price_val = current.get(etf)
        if pd.notna(long_ma) and long_ma > 0:
            scores[etf] = (price_val / long_ma) - 1.0
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}


def strategy_long_ma_mean_reversion_monthly(prices_until_t, state):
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
