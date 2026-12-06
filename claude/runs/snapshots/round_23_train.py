"""Round 23: single broad-market trend switch using the benchmark ETF's own
ma_ratio_20_60 (not per-asset trend filtering like R5, not breadth-count like R11)."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
MARKET_PROXY = "510300"
OFF_REGIME_SCALE = 0.30

def strategy_market_trend_switch(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    available = [etf for etf in ETFS if etf in prices_until_t.columns and pd.notna(current.get(etf))]
    if not available:
        return {}
    base_weight = min(1.0 / len(available), MAX_SINGLE_POSITION)

    trend_col = f"{MARKET_PROXY}_ma_ratio_20_60"
    scale = OFF_REGIME_SCALE
    trend_val = current.get(trend_col)
    if pd.notna(trend_val) and trend_val > 1.0:
        scale = 1.0

    return {etf: base_weight * scale for etf in available}
# === ALLOWED ZONE END ===
