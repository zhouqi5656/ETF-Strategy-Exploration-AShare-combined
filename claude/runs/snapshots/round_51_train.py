"""Round 51 (MANDATORY DIRECTIONAL EXPLORATION): absolute (time-series)
momentum filter with inverse-volatility (risk-parity-style) weighting and
variable cash buffer. Materially different mechanism from the R44-R50
breadth-gated cross-sectional Top-N regime-switch family on three axes:
(1) selection is per-asset absolute/time-series (each ETF independently
qualifies if its own 12m momentum > 0), not cross-sectional relative
ranking into a fixed Top-N; (2) the number of held ETFs is variable
(0-30) rather than a fixed basket size; (3) weighting among qualifying
ETFs is inverse-20d-volatility (risk-parity-style), not equal weight.
When zero ETFs qualify (broad absolute-momentum breakdown), the portfolio
holds cash entirely -- no forced always-invested fallback basket.
Single falsifiable question: does per-asset absolute-momentum filtering
combined with risk-parity weighting improve pooled CAGR and/or MaxDD
versus the cross-sectional Top-N regime-switch family (R44-R50).
Monthly rebalance."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
    qualifying_inv_vol = {}
    for etf in ETFS:
        mom_col = f"{etf}_momentum_12m"
        vol_col = f"{etf}_volatility_20d"
        if etf not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        if pd.isna(price_val):
            continue
        mom_val = current.get(mom_col) if mom_col in prices_until_t.columns else None
        vol_val = current.get(vol_col) if vol_col in prices_until_t.columns else None
        if pd.isna(mom_val) or pd.isna(vol_val) or vol_val is None or vol_val <= 0:
            continue
        if mom_val > 0:
            qualifying_inv_vol[etf] = 1.0 / float(vol_val)

    if not qualifying_inv_vol:
        return {}

    total_inv_vol = sum(qualifying_inv_vol.values())
    if total_inv_vol <= 0:
        return {}

    raw_weights = {etf: w / total_inv_vol for etf, w in qualifying_inv_vol.items()}
    capped = {etf: min(w, MAX_SINGLE_POSITION) for etf, w in raw_weights.items()}
    return capped


def strategy_absolute_momentum_risk_parity_monthly(prices_until_t, state):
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
