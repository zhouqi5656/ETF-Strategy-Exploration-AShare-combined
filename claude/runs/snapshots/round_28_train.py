"""Round 28: trailing realized Sharpe ratio weighting (risk-adjusted strength),
distinct from R2 (raw momentum only) and R6/R21/R27 (pure risk-minimization,
ignoring expected return entirely)."""
import numpy as np
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
LOOKBACK = 120

def strategy_trailing_sharpe_weighted(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns or pd.isna(current.get(etf)):
            continue
        series = prices_until_t[etf].tail(LOOKBACK + 1)
        rets = series.pct_change(fill_method=None).dropna()
        if len(rets) < LOOKBACK * 0.8:
            continue
        mu = rets.mean()
        sigma = rets.std()
        if sigma is None or not np.isfinite(sigma) or sigma <= 0:
            continue
        sharpe = mu / sigma
        scores[etf] = max(sharpe, 0.0)
    if not scores:
        return {}
    total = sum(scores.values())
    if total <= 0:
        n = len(scores)
        weight = min(1.0 / n, MAX_SINGLE_POSITION)
        return {etf: weight for etf in scores}
    weights = {etf: min(v / total, MAX_SINGLE_POSITION) for etf, v in scores.items()}
    return weights
# === ALLOWED ZONE END ===
