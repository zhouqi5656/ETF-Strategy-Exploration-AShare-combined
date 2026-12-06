"""Round 36 (EXPLOIT): dual momentum (Antonacci-style) -- combines R34's
absolute (time-series sign) momentum filter with R2's relative (cross-
sectional) momentum ranking into one coherent mechanism, weighted via R17's
validated rank-tilt. Monthly rebalance. Natural de-risking: when fewer than
TOP_N assets pass the absolute filter, only the qualifying ones are held."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 10

def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        mom_col = f"{etf}_momentum_12m"
        if etf not in prices_until_t.columns or mom_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        mom_val = current.get(mom_col)
        if pd.notna(price_val) and pd.notna(mom_val) and mom_val > 0:
            scores[etf] = mom_val
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = ranked[:min(TOP_N, len(ranked))]
    n = len(selected)
    if n == 1:
        return {selected[0][0]: MAX_SINGLE_POSITION}
    sorted_etfs = [etf for etf, _ in sorted(selected, key=lambda kv: kv[1])]
    rank_score = {etf: idx for idx, etf in enumerate(sorted_etfs)}
    total_rank = sum(rank_score.values())
    if total_rank <= 0:
        weight = min(1.0 / n, MAX_SINGLE_POSITION)
        return {etf: weight for etf, _ in selected}
    weights = {etf: min(r / total_rank, MAX_SINGLE_POSITION) for etf, r in rank_score.items()}
    return weights


def strategy_dual_momentum_monthly(prices_until_t, state):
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
