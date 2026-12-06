"""Round 54: breadth-gated regime switch with a fully-invested absolute-
momentum attack leg. Regime signal and defensive leg are unchanged from R44
(bull = >=50% of tradable ETFs have positive 6m momentum; otherwise hold the
lowest-20d-volatility Top5 equal weight).

Attack leg (bull regime): per-asset absolute filter (12m momentum > 0), then
the Top-N (N<=5) qualifiers by 12m momentum, weighted by inverse 20d
volatility within the selected basket only. Weights are normalised to sum to
1 and the single-position cap is applied with iterative redistribution of the
excess to the uncapped names, so the basket stays fully invested even when
fewer than 5 ETFs qualify. If the qualifiers cannot absorb 100% under the cap
(e.g. only one qualifier), the remainder goes to the lowest-volatility ETFs
not already held. If nobody qualifies, the defensive basket is used.

Prior absolute-momentum variants normalised inverse-volatility weights over
every qualifier (including very-low-volatility ETFs) and clipped at the cap
without redistribution, leaving a large part of the book in cash. This round
removes that leak: selection is limited to Top-N by momentum, and clipped
weight is redistributed. Monthly rebalance, always fully invested.
"""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 5
BREADTH_THRESHOLD = 0.5


def _cap_and_redistribute(weights):
    w = dict(weights)
    for _ in range(len(w) + 1):
        over = [k for k, v in w.items() if v > MAX_SINGLE_POSITION + 1e-12]
        if not over:
            break
        excess = sum(w[k] - MAX_SINGLE_POSITION for k in over)
        for k in over:
            w[k] = MAX_SINGLE_POSITION
        free = {k: v for k, v in w.items()
                if k not in over and v < MAX_SINGLE_POSITION - 1e-12}
        total_free = sum(free.values())
        if not free or total_free <= 0:
            break
        for k, v in free.items():
            w[k] = v + excess * v / total_free
    return w


def _valid_vols(prices_until_t, current):
    vols = {}
    for etf in ETFS:
        vol_col = f"{etf}_volatility_20d"
        if etf not in prices_until_t.columns or vol_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        vol_val = current.get(vol_col)
        if pd.notna(price_val) and pd.notna(vol_val) and vol_val > 0:
            vols[etf] = float(vol_val)
    return vols


def _risk_off_low_vol(prices_until_t, current):
    vols = _valid_vols(prices_until_t, current)
    if not vols:
        return {}
    ranked = sorted(vols.items(), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _risk_on_abs_momentum_full(prices_until_t, current):
    vols = _valid_vols(prices_until_t, current)
    if not vols:
        return {}
    qualifiers = {}
    for etf, vol in vols.items():
        col = f"{etf}_momentum_12m"
        if col not in prices_until_t.columns:
            continue
        mom = current.get(col)
        if pd.notna(mom) and mom > 0:
            qualifiers[etf] = float(mom)
    if not qualifiers:
        return _risk_off_low_vol(prices_until_t, current)

    ranked = sorted(qualifiers.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:TOP_N]]

    inv = {etf: 1.0 / vols[etf] for etf in selected}
    total_inv = sum(inv.values())
    weights = {etf: v / total_inv for etf, v in inv.items()}
    weights = _cap_and_redistribute(weights)

    remainder = 1.0 - sum(weights.values())
    if remainder > 1e-9:
        pool = sorted(((e, v) for e, v in vols.items() if e not in weights),
                      key=lambda kv: kv[1])
        for etf, _ in pool:
            if remainder <= 1e-9:
                break
            add = min(remainder, MAX_SINGLE_POSITION)
            weights[etf] = add
            remainder -= add
    return weights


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
        combined = _risk_on_abs_momentum_full(prices_until_t, current)
    else:
        combined = _risk_off_low_vol(prices_until_t, current)

    if not combined:
        return {}
    return {etf: min(w, MAX_SINGLE_POSITION) for etf, w in combined.items()}


def strategy_breadth_gated_abs_momentum_fullinvest_monthly(prices_until_t, state):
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
