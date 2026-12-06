"""Round 30 (CSCV audit checkpoint): inverse idiosyncratic-volatility weighting.
Residual volatility after regressing each ETF's returns on the benchmark
(510300), distinct from R6 (total vol), R24 (downside vol), and R8/R20
(raw correlation level, not regression residual)."""
import numpy as np
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
LOOKBACK = 120
MARKET_PROXY = "510300"

def strategy_inverse_idio_vol_weighted(prices_until_t, state):
    if prices_until_t.empty or MARKET_PROXY not in prices_until_t.columns:
        return {}
    current = prices_until_t.iloc[-1]
    available = [etf for etf in ETFS if etf in prices_until_t.columns and pd.notna(current.get(etf))]
    if not available:
        return {}

    window = prices_until_t[list(set(available + [MARKET_PROXY]))].tail(LOOKBACK + 1)
    rets = window.pct_change(fill_method=None).iloc[1:]
    market_ret = rets[MARKET_PROXY]
    if market_ret.notna().sum() < LOOKBACK * 0.8:
        weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
        return {etf: weight for etf in available}
    market_var = market_ret.var()
    if not np.isfinite(market_var) or market_var <= 0:
        weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
        return {etf: weight for etf in available}

    inv_idio = {}
    for etf in available:
        asset_ret = rets[etf]
        joint = pd.concat([asset_ret, market_ret], axis=1).dropna()
        if len(joint) < LOOKBACK * 0.8:
            continue
        a = joint.iloc[:, 0]
        m = joint.iloc[:, 1]
        cov_am = ((a - a.mean()) * (m - m.mean())).mean()
        beta = cov_am / market_var if market_var > 0 else 0.0
        alpha = a.mean() - beta * m.mean()
        residual = a - (alpha + beta * m)
        idio_vol = residual.std()
        if idio_vol is not None and np.isfinite(idio_vol) and idio_vol > 0:
            inv_idio[etf] = 1.0 / idio_vol

    if not inv_idio:
        weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
        return {etf: weight for etf in available}
    total = sum(inv_idio.values())
    weights = {etf: min(v / total, MAX_SINGLE_POSITION) for etf, v in inv_idio.items()}
    return weights
# === ALLOWED ZONE END ===
