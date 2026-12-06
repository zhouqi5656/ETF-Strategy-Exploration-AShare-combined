"""Round 38 (EXPLOIT): apply R17's validated continuous rank-tilt weighting
to R37's volatility-compression signal (currently the strongest discovery),
replacing R37's hard Top-10 cutoff. Single weighting-scheme dimension
change, monthly rebalance."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
SHORT_WINDOW = 20
LONG_WINDOW = 120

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
    # Continuous rank tilt: most-compressed (lowest ratio) gets the largest
    # weight; least-compressed gets ~0.
    n = len(scores)
    if n == 1:
        return {next(iter(scores)): MAX_SINGLE_POSITION}
    sorted_etfs = sorted(scores, key=scores.get, reverse=True)  # descending ratio: most compressed ranked last -> highest rank_score after inversion
    rank_score = {etf: idx for idx, etf in enumerate(sorted_etfs)}
    total_rank = sum(rank_score.values())
    if total_rank <= 0:
        weight = min(1.0 / n, MAX_SINGLE_POSITION)
        return {etf: weight for etf in scores}
    weights = {etf: min(r / total_rank, MAX_SINGLE_POSITION) for etf, r in rank_score.items()}
    return weights


def strategy_volatility_compression_rank_tilt_monthly(prices_until_t, state):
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
