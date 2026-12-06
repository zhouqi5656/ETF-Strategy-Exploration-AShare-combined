"""Round 24: full-universe inverse downside-volatility weighting (asymmetric
risk aversion), distinct from R6 (symmetric total-volatility inverse weighting)
and R13 (Top-K hard selection by downside volatility)."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_inverse_downside_vol_weighted(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    inv_risk = {}
    for etf in ETFS:
        dvol_col = f"{etf}_downside_volatility_60d"
        price_val = current.get(etf)
        dvol_val = current.get(dvol_col)
        if pd.notna(price_val) and pd.notna(dvol_val) and dvol_val > 0:
            inv_risk[etf] = 1.0 / dvol_val
    if not inv_risk:
        return {}
    total = sum(inv_risk.values())
    weights = {etf: min(v / total, MAX_SINGLE_POSITION) for etf, v in inv_risk.items()}
    return weights
# === ALLOWED ZONE END ===
