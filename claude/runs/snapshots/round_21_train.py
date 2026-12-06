"""Round 21 (mandatory directional explore): global minimum-variance portfolio
using the full covariance matrix, not just univariate inverse-volatility (R6)."""
import numpy as np
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
LOOKBACK = 120

def strategy_global_min_variance(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    available = [etf for etf in ETFS if etf in prices_until_t.columns and pd.notna(current.get(etf))]
    if not available:
        return {}

    window = prices_until_t[available].tail(LOOKBACK + 1)
    rets = window.pct_change(fill_method=None).dropna(how="all").iloc[1:]
    valid = [etf for etf in available if rets[etf].notna().sum() >= LOOKBACK * 0.8]
    if len(valid) < 2:
        weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
        return {etf: weight for etf in available}

    rets_valid = rets[valid].dropna()
    if len(rets_valid) < 20:
        weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
        return {etf: weight for etf in available}

    cov = rets_valid.cov().values
    n = len(valid)
    try:
        inv_cov = np.linalg.pinv(cov)
        ones = np.ones(n)
        raw_w = inv_cov @ ones
        raw_w = np.clip(raw_w, 0.0, None)
        total = raw_w.sum()
        if not np.isfinite(total) or total <= 0:
            weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
            return {etf: weight for etf in available}
        norm_w = raw_w / total
    except np.linalg.LinAlgError:
        weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
        return {etf: weight for etf in available}

    weights = {etf: float(w) for etf, w in zip(valid, norm_w)}
    capped = {etf: min(w, MAX_SINGLE_POSITION) for etf, w in weights.items()}
    cap_total = sum(capped.values())
    if cap_total <= 0:
        weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
        return {etf: weight for etf in available}
    final = {etf: min(w / cap_total, MAX_SINGLE_POSITION) for etf, w in capped.items()}
    return final
# === ALLOWED ZONE END ===
