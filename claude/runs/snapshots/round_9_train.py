"""Round 9: cross-sectional short/long volume ratio (liquidity surge) Top-K."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 10

def strategy_volume_surge_topk(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        amt_col = f"{etf}_amount_ratio_5_60"
        if etf not in prices_until_t.columns or amt_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        amt_val = current.get(amt_col)
        if pd.notna(price_val) and pd.notna(amt_val):
            scores[etf] = amt_val
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}
# === ALLOWED ZONE END ===
