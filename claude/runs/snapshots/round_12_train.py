"""Round 12: cross-sectional deepest drawdown-from-120d-high (contrarian dip-buy) Top-K."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 10

def strategy_deep_drawdown_contrarian_topk(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        dd_col = f"{etf}_drawdown_from_high_120d"
        if etf not in prices_until_t.columns or dd_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        dd_val = current.get(dd_col)
        if pd.notna(price_val) and pd.notna(dd_val):
            scores[etf] = dd_val
    if not scores:
        return {}
    # Most negative drawdown_from_high_120d = deepest pullback from recent high.
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}
# === ALLOWED ZONE END ===
