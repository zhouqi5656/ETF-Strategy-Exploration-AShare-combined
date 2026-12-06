"""Round 27: equal risk contribution (ERC) portfolio via multiplicative
fixed-point iteration, distinct from R6 (naive inverse-vol, ignores
covariance) and R21 (global minimum-variance, minimizes total variance)."""
import numpy as np
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
LOOKBACK = 120
MAX_ITER = 200

def strategy_equal_risk_contribution(prices_until_t, state):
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
    if np.any(np.diag(cov) <= 0):
        weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
        return {etf: weight for etf in available}

    # Multiplicative fixed-point iteration toward equal risk contribution.
    w = np.ones(n) / n
    for _ in range(MAX_ITER):
        port_var = w @ cov @ w
        if not np.isfinite(port_var) or port_var <= 0:
            break
        mctr = cov @ w
        rc = w * mctr
        rc = np.clip(rc, 1e-12, None)
        target = port_var / n
        w = w * np.sqrt(target / rc)
        w = np.clip(w, 1e-8, None)
        w = w / w.sum()

    weights = {etf: float(v) for etf, v in zip(valid, w)}
    capped = {etf: min(v, MAX_SINGLE_POSITION) for etf, v in weights.items()}
    cap_total = sum(capped.values())
    if cap_total <= 0:
        weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
        return {etf: weight for etf in available}
    final = {etf: min(v / cap_total, MAX_SINGLE_POSITION) for etf, v in capped.items()}
    return final
# === ALLOWED ZONE END ===
