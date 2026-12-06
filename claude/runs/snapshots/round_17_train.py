"""Round 17: continuous rank-weighted momentum tilt (no hard Top-K cutoff)."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_momentum_rank_tilt(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        mom_col = f"{etf}_momentum_6m"
        if etf not in prices_until_t.columns or mom_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        mom_val = current.get(mom_col)
        if pd.notna(price_val) and pd.notna(mom_val):
            scores[etf] = mom_val
    if not scores:
        return {}
    n = len(scores)
    if n == 1:
        return {next(iter(scores)): MAX_SINGLE_POSITION}
    sorted_etfs = sorted(scores, key=scores.get)
    rank_score = {etf: idx for idx, etf in enumerate(sorted_etfs)}
    total_rank = sum(rank_score.values())
    if total_rank <= 0:
        weight = min(1.0 / n, MAX_SINGLE_POSITION)
        return {etf: weight for etf in scores}
    weights = {etf: min(r / total_rank, MAX_SINGLE_POSITION) for etf, r in rank_score.items()}
    return weights
# === ALLOWED ZONE END ===
