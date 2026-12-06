"""Round 48: breadth-gated regime switch, defensive leg upgraded to a
bond/gold-like dual screen. Attack leg unchanged from R44 (single 12m
momentum Top5, the best pooled-return version found so far). Defensive leg
replaced: instead of R44's single lowest-20d-volatility ranking, rank by
the average of (lowest 20d volatility rank, lowest 60d correlation-to-market
rank) -- approximating true hedge assets (low vol AND low co-movement with
equities), rather than merely low-volatility equity ETFs that may still
fall with the broad market in a real bear phase. Single-variable test:
does adding the correlation dimension to the defensive leg improve pooled
CAGR/MaxDD vs. R44. Monthly rebalance, always fully invested."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 5
BREADTH_THRESHOLD = 0.5


def _risk_on_momentum_12m(prices_until_t, current):
    scores = {}
    for etf in ETFS:
        col = f"{etf}_momentum_12m"
        if etf not in prices_until_t.columns or col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        val = current.get(col)
        if pd.notna(price_val) and pd.notna(val):
            scores[etf] = float(val)
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _risk_off_low_vol_low_corr(prices_until_t, current):
    vol_vals, corr_vals = {}, {}
    for etf in ETFS:
        vol_col = f"{etf}_volatility_20d"
        corr_col = f"{etf}_correlation_to_market_60d"
        if etf not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        if pd.isna(price_val):
            continue
        v = current.get(vol_col)
        c = current.get(corr_col)
        if vol_col in prices_until_t.columns and pd.notna(v) and v > 0:
            vol_vals[etf] = float(v)
        if corr_col in prices_until_t.columns and pd.notna(c):
            corr_vals[etf] = float(c)

    eligible = [etf for etf in vol_vals if etf in corr_vals]
    if not eligible:
        return {}

    vol_rank = {etf: r for r, (etf, _) in enumerate(
        sorted(((e, vol_vals[e]) for e in eligible), key=lambda kv: kv[1]))}
    corr_rank = {etf: r for r, (etf, _) in enumerate(
        sorted(((e, corr_vals[e]) for e in eligible), key=lambda kv: kv[1]))}
    n = len(eligible)
    if n < 2:
        avg_rank = {etf: 0.0 for etf in eligible}
    else:
        avg_rank = {etf: (vol_rank[etf] + corr_rank[etf]) / (2 * (n - 1)) for etf in eligible}

    ranked = sorted(avg_rank.items(), key=lambda kv: kv[1])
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
        combined = _risk_on_momentum_12m(prices_until_t, current)
    else:
        combined = _risk_off_low_vol_low_corr(prices_until_t, current)

    if not combined:
        return {}
    capped = {etf: min(w, MAX_SINGLE_POSITION) for etf, w in combined.items()}
    return capped


def strategy_breadth_gated_hedge_defense_monthly(prices_until_t, state):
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
