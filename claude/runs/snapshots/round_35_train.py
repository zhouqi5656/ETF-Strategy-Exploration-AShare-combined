"""Round 35 (EXPLOIT): apply R17's validated finding (continuous rank-tilt
weighting beats hard Top-N cutoff) to R33's strongest base signal (252-day
moving-average deviation), instead of R33's hard Top-10 cutoff. Single
weighting-scheme dimension change, monthly rebalance."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
MA_WINDOW = 252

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
    # Continuous rank tilt: more negative deviation (deeper discount to its
    # own long-run mean) gets a larger weight; least-deviated gets ~0.
    n = len(scores)
    if n == 1:
        return {next(iter(scores)): MAX_SINGLE_POSITION}
    sorted_etfs = sorted(scores, key=scores.get, reverse=True)  # ascending deviation rank: largest deviation ranked last
    rank_score = {etf: idx for idx, etf in enumerate(sorted_etfs)}
    total_rank = sum(rank_score.values())
    if total_rank <= 0:
        weight = min(1.0 / n, MAX_SINGLE_POSITION)
        return {etf: weight for etf in scores}
    weights = {etf: min(r / total_rank, MAX_SINGLE_POSITION) for etf, r in rank_score.items()}
    return weights


def strategy_long_ma_reversion_rank_tilt_monthly(prices_until_t, state):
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
