"""Round 47: breadth-gated regime switch (R44/R45 risk framework retained
unchanged -- defensive leg = formula-based lowest-20d-volatility Top5,
regime signal = 6m-momentum breadth >= 0.5). Risk-on leg replaced with a
multi-horizon momentum consensus: average cross-sectional rank of 3m, 6m,
and 12m momentum (same-direction trend signals reinforcing each other),
instead of R45's blend with mean-reversion/vol-compression sleeves, which
R45 showed dilutes bull-phase returns. Single-variable test: does
momentum-horizon consensus (vs. cross-strategy diversification) raise
attack-phase CAGR. Monthly rebalance, always fully invested."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 5
BREADTH_THRESHOLD = 0.5
MOMENTUM_FACTORS = ("momentum_3m", "momentum_6m", "momentum_12m")


def _risk_on_momentum_consensus(prices_until_t, current):
    per_factor_ranks = {}
    for factor in MOMENTUM_FACTORS:
        values = {}
        for etf in ETFS:
            col = f"{etf}_{factor}"
            if etf not in prices_until_t.columns or col not in prices_until_t.columns:
                continue
            price_val = current.get(etf)
            val = current.get(col)
            if pd.notna(price_val) and pd.notna(val):
                values[etf] = float(val)
        if len(values) < 2:
            continue
        ranked = sorted(values.items(), key=lambda kv: kv[1])
        n = len(ranked)
        for idx, (etf, _) in enumerate(ranked):
            per_factor_ranks.setdefault(etf, []).append(idx / (n - 1))

    if not per_factor_ranks:
        return {}
    avg_rank = {etf: sum(rs) / len(rs) for etf, rs in per_factor_ranks.items() if len(rs) == len(MOMENTUM_FACTORS)}
    if not avg_rank:
        return {}
    ranked = sorted(avg_rank.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _risk_off_low_vol(prices_until_t, current):
    scores = {}
    for etf in ETFS:
        vol_col = f"{etf}_volatility_20d"
        if etf not in prices_until_t.columns or vol_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        vol_val = current.get(vol_col)
        if pd.notna(price_val) and pd.notna(vol_val) and vol_val > 0:
            scores[etf] = vol_val
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
    mom6 = {}
    for etf in ETFS:
        col = f"{etf}_momentum_6m"
        if etf not in prices_until_t.columns or col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        val = current.get(col)
        if pd.notna(price_val) and pd.notna(val):
            mom6[etf] = float(val)
    if not mom6:
        return {}
    breadth = sum(1 for v in mom6.values() if v > 0) / len(mom6)

    if breadth >= BREADTH_THRESHOLD:
        combined = _risk_on_momentum_consensus(prices_until_t, current)
    else:
        combined = _risk_off_low_vol(prices_until_t, current)

    if not combined:
        return {}
    capped = {etf: min(w, MAX_SINGLE_POSITION) for etf, w in combined.items()}
    return capped


def strategy_breadth_gated_momentum_consensus_monthly(prices_until_t, state):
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
