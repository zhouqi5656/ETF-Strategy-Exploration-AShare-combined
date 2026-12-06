"""Round 10: equal-weight base with aggregate-volatility-based exposure scaling (de-risking overlay)."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
VOL_TARGET = 0.15  # annualized target volatility level for the de-risking overlay

def strategy_vol_target_equal_weight(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    available = []
    vols = []
    for etf in ETFS:
        vol_col = f"{etf}_volatility_20d"
        if etf not in prices_until_t.columns or vol_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        vol_val = current.get(vol_col)
        if pd.notna(price_val):
            available.append(etf)
            if pd.notna(vol_val) and vol_val > 0:
                vols.append(vol_val)
    if not available:
        return {}
    base_weight = min(1.0 / len(available), MAX_SINGLE_POSITION)
    if vols:
        avg_vol = sum(vols) / len(vols)
        scale = min(1.0, VOL_TARGET / avg_vol) if avg_vol > 0 else 1.0
    else:
        scale = 1.0
    return {etf: base_weight * scale for etf in available}
# === ALLOWED ZONE END ===
