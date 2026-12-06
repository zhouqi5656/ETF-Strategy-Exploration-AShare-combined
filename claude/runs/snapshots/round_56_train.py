"""Round 56: breadth+volatility dual-confirmation regime gate (R52, threshold
relaxed from <=1.0x to <=1.1x rolling median) combined with a Top-4,
risk-parity-weighted attack leg built on R54's validated cap-and-redistribute
mechanism, but using R55's fullinvest-by-scaling-the-selected-basket fix
instead of R54's defensive-basket fill when the cap still leaves the book
short of 100%. Defensive leg unchanged from R44 (lowest-20d-volatility Top5
equal weight).

Regime signal: bull requires BOTH (a) R44's original condition -- >=50% of
tradable ETFs have positive 6m momentum, AND (b) a volatility-structure
confirmation -- the cross-sectional average 20d volatility across all
tradable ETFs (a formula-based broad-market proxy, not any single named
index/ETF) is at or below 1.1x its own trailing 120-day rolling median. This
relaxes R52's strict 1.0x threshold to reduce over-frequent defensive
triggers in choppy-but-healthy markets, while still catching an acute
systemic spike (like 2015H1) early. If either condition fails, the
defensive leg is held.

Attack leg (bull regime): per-asset absolute filter (12m momentum > 0), then
the Top-4 qualifiers by 12m momentum, weighted by inverse 20d volatility
within the selected basket only. Weights are normalised to sum to 1 and the
single-position cap (50%) is applied with iterative redistribution of excess
to uncapped names (R54's validated fix). If cap+redistribution still leaves
the book short of 100% (only possible when too few names qualify for the cap
to absorb full investment, e.g. a single selected name capped at 50%), the
ALREADY-SELECTED names are scaled up proportionally, overriding the cap,
until the book is fully invested -- no outside defensive name is ever added
purely to fill space (R55's fix, replacing R54's defensive-basket fill). If
nobody qualifies (zero names with positive 12m momentum), the defensive leg
is used instead. Monthly rebalance, always fully invested.
"""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
ATTACK_TOP_N = 4
DEFENSIVE_TOP_N = 5
BREADTH_THRESHOLD = 0.5
VOL_HISTORY_WINDOW = 120
VOL_RELAX_MULTIPLIER = 1.1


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
    selected = [etf for etf, _ in ranked[:min(DEFENSIVE_TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _risk_on_abs_momentum_topn_fullinvest(prices_until_t, current):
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
        # Nothing has positive absolute momentum: no selected name left to
        # scale up, fall back to the R44 defensive low-volatility basket.
        return _risk_off_low_vol(prices_until_t, current)

    ranked = sorted(qualifiers.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:ATTACK_TOP_N]]

    inv = {etf: 1.0 / vols[etf] for etf in selected}
    total_inv = sum(inv.values())
    weights = {etf: v / total_inv for etf, v in inv.items()}

    weights = _cap_and_redistribute(weights)

    invested = sum(weights.values())
    if invested < 1.0 - 1e-9:
        # Too few qualifiers for the cap to absorb full investment (e.g. a
        # single selected name capped at 50%). Scale the already-selected
        # names up proportionally -- not an outside defensive name -- to
        # close the gap (R55's fix), accepting the resulting concentration.
        scale = 1.0 / invested
        weights = {etf: v * scale for etf, v in weights.items()}

    return weights


def _market_avg_volatility_series(prices_until_t):
    """Formula-based broad-market volatility proxy: cross-sectional mean of
    each ETF's own 20d volatility factor, at every historical date. Not tied
    to any single named index/ETF."""
    vol_cols = [f"{etf}_volatility_20d" for etf in ETFS if f"{etf}_volatility_20d" in prices_until_t.columns]
    if not vol_cols:
        return pd.Series(dtype=float)
    return prices_until_t[vol_cols].mean(axis=1, skipna=True)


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
    momentum_bull = breadth >= BREADTH_THRESHOLD

    vol_series = _market_avg_volatility_series(prices_until_t)
    vol_series = vol_series.dropna()
    vol_structure_healthy = False
    if len(vol_series) >= 2:
        window = vol_series.iloc[-VOL_HISTORY_WINDOW:] if len(vol_series) >= VOL_HISTORY_WINDOW else vol_series
        rolling_median = window.median()
        current_vol = vol_series.iloc[-1]
        if pd.notna(current_vol) and pd.notna(rolling_median):
            vol_structure_healthy = current_vol <= rolling_median * VOL_RELAX_MULTIPLIER

    if momentum_bull and vol_structure_healthy:
        combined = _risk_on_abs_momentum_topn_fullinvest(prices_until_t, current)
    else:
        combined = _risk_off_low_vol(prices_until_t, current)

    return combined


def strategy_breadth_vol_dual_confirm_top4_fullinvest_monthly(prices_until_t, state):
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
