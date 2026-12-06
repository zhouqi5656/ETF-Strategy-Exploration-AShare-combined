"""Round 4: short-term (5-day) cross-sectional mean-reversion / reversal."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 10

def strategy_short_reversal_topk(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        rev_col = f"{etf}_short_reversal_5d"
        if etf not in prices_until_t.columns or rev_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        rev_val = current.get(rev_col)
        if pd.notna(price_val) and pd.notna(rev_val):
            scores[etf] = rev_val
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}
# === ALLOWED ZONE END ===
