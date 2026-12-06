"""Round 55: absolute-momentum + inverse-volatility weighting (R51/R53's
core selection and weighting mechanism), now pushed to full investment by
scaling the SELECTED basket itself rather than filling the gap with
outside defensive names.

Selection/weighting unchanged from R51: per-asset 12m absolute momentum > 0
qualifies (count floats with market conditions, from 0 to len(ETFS));
qualifiers are weighted by inverse 20d volatility (risk parity). The
single-position cap (50%) is applied with iterative redistribution of
excess weight to other uncapped qualifiers (the fix validated in R54).

R53 then filled any uninvested remainder with the R44 defensive low-vol
basket (names NOT already selected) -- this round removes that step.
Instead, if cap+redistribution still leaves the book short of 100% (this
can only happen when too few names qualify for the cap to absorb a full
allocation, e.g. a single qualifier capped at 50%), the ALREADY-SELECTED
names are scaled up proportionally, overriding the cap, until the book is
fully invested. This keeps 100% of the exposure inside the absolute-
momentum-filtered, risk-parity-weighted set -- no unrelated low-volatility
name is ever added purely to fill space -- at the cost of higher
single-name concentration in the rare case of very few qualifiers.

The defensive low-volatility basket is used ONLY when zero ETFs qualify
(no asset has positive 12m absolute momentum), since there is then no
selected name left to scale. Monthly rebalance.
"""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
DEFENSIVE_TOP_N = 5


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


def _defensive_low_vol(prices_until_t, current):
    vols = _valid_vols(prices_until_t, current)
    if not vols:
        return {}
    ranked = sorted(vols.items(), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:min(DEFENSIVE_TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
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
            qualifiers[etf] = vol

    if not qualifiers:
        # Extreme bear market: nothing has positive absolute momentum, so
        # there is no selected name to scale up. Fall back to the R44
        # defensive low-volatility basket.
        return _defensive_low_vol(prices_until_t, current)

    inv = {etf: 1.0 / vol for etf, vol in qualifiers.items()}
    total_inv = sum(inv.values())
    weights = {etf: v / total_inv for etf, v in inv.items()}

    weights = _cap_and_redistribute(weights)

    invested = sum(weights.values())
    if invested < 1.0 - 1e-9:
        # Too few qualifiers for the cap to absorb full investment (e.g. a
        # single qualifier capped at 50%). Scale the already-selected
        # names up proportionally -- not an outside defensive name -- to
        # close the gap, accepting the resulting concentration.
        scale = 1.0 / invested
        weights = {etf: v * scale for etf, v in weights.items()}

    return weights


def strategy_absolute_momentum_risk_parity_fullinvest_monthly(prices_until_t, state):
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
