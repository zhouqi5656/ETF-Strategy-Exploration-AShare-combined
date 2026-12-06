"""Round 20: cross-sectional highest correlation-to-market (high-beta concentration) Top-K."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 10

def strategy_high_correlation_topk(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        corr_col = f"{etf}_correlation_to_market_60d"
        if etf not in prices_until_t.columns or corr_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        corr_val = current.get(corr_col)
        if pd.notna(price_val) and pd.notna(corr_val):
            scores[etf] = corr_val
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}
# === ALLOWED ZONE END ===
