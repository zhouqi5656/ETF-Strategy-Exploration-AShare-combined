"""Round 6: full-universe inverse-volatility (risk-parity style) weighting, no selection."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_inverse_volatility_full(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    inv_vol = {}
    for etf in ETFS:
        vol_col = f"{etf}_volatility_20d"
        if etf not in prices_until_t.columns or vol_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        vol_val = current.get(vol_col)
        if pd.notna(price_val) and pd.notna(vol_val) and vol_val > 1e-6:
            inv_vol[etf] = 1.0 / vol_val
    if not inv_vol:
        return {}
    total = sum(inv_vol.values())
    weights = {etf: min(v / total, MAX_SINGLE_POSITION) for etf, v in inv_vol.items()}
    return weights
# === ALLOWED ZONE END ===
