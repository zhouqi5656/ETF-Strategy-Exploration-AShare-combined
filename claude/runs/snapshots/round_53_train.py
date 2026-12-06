"""Round 53: absolute-momentum + inverse-volatility weighting (R51's core
mechanism), with the cash-buffer fallback removed. R51 showed the
absolute-momentum-filter + risk-parity-weight mechanism has very low risk
(MaxDD -3.47%) but leaves ~29% of weight in cash on average, capping CAGR
at 2.99%. Single-variable test: keep R51's selection rule (per-asset 12m
absolute momentum > 0 qualifies) and weighting rule (inverse 20d
volatility among qualifiers) unchanged, but when fewer than TOP_N ETFs
qualify (including zero), fill the remaining capacity with R44's already-
validated defensive basket (lowest-20d-volatility ETFs, excluding any
already selected) instead of leaving it as cash. This keeps the absolute-
momentum/risk-parity selection logic active while removing the cash drag,
testing whether combining R51's low-risk selection with near-full
investment raises pooled CAGR. Monthly rebalance."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 5


def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]

    # Step 1: R51's absolute-momentum qualifiers with inverse-vol weights.
    qualifying_inv_vol = {}
    all_vols = {}
    for etf in ETFS:
        mom_col = f"{etf}_momentum_12m"
        vol_col = f"{etf}_volatility_20d"
        if etf not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        if pd.isna(price_val):
            continue
        vol_val = current.get(vol_col) if vol_col in prices_until_t.columns else None
        if pd.notna(vol_val) and vol_val is not None and vol_val > 0:
            all_vols[etf] = float(vol_val)
        mom_val = current.get(mom_col) if mom_col in prices_until_t.columns else None
        if pd.isna(mom_val) or pd.isna(vol_val) or vol_val is None or vol_val <= 0:
            continue
        if mom_val > 0:
            qualifying_inv_vol[etf] = 1.0 / float(vol_val)

    n_qualifying = len(qualifying_inv_vol)

    # Step 2: if fewer than TOP_N qualify, fill remaining slots with R44's
    # defensive basket (lowest 20d volatility among non-qualifying ETFs).
    fill_etfs = []
    if n_qualifying < TOP_N:
        need = TOP_N - n_qualifying
        remaining = {etf: v for etf, v in all_vols.items() if etf not in qualifying_inv_vol}
        ranked_remaining = sorted(remaining.items(), key=lambda kv: kv[1])
        fill_etfs = [etf for etf, _ in ranked_remaining[:need]]

    if not qualifying_inv_vol and not fill_etfs:
        return {}

    total_inv_vol = sum(qualifying_inv_vol.values())
    if total_inv_vol > 0:
        qualifying_frac = n_qualifying / TOP_N if n_qualifying < TOP_N else 1.0
        weights = {etf: (w / total_inv_vol) * qualifying_frac for etf, w in qualifying_inv_vol.items()}
    else:
        weights = {}

    if fill_etfs:
        fill_weight_total = 1.0 - sum(weights.values())
        if fill_weight_total > 0:
            w_each = fill_weight_total / len(fill_etfs)
            for etf in fill_etfs:
                weights[etf] = weights.get(etf, 0.0) + w_each

    if not weights:
        return {}
    capped = {etf: min(w, MAX_SINGLE_POSITION) for etf, w in weights.items()}
    return capped


def strategy_absolute_momentum_risk_parity_filled_monthly(prices_until_t, state):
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
