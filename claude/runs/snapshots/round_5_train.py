"""Round 5: time-series trend filter (binary in/out by MA20>MA60), equal-weight among qualifiers."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_trend_filter_ma_ratio(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    qualifying = []
    for etf in ETFS:
        ratio_col = f"{etf}_ma_ratio_20_60"
        if etf not in prices_until_t.columns or ratio_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        ratio_val = current.get(ratio_col)
        if pd.notna(price_val) and pd.notna(ratio_val) and ratio_val > 1.0:
            qualifying.append(etf)
    if not qualifying:
        return {}
    weight = min(1.0 / len(qualifying), MAX_SINGLE_POSITION)
    return {etf: weight for etf in qualifying}
# === ALLOWED ZONE END ===
