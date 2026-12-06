"""Round 31 (mandatory directional explore): extreme concentration Top-3 by
12m momentum. Tests portfolio concentration itself as an independent
mechanism -- all prior selection strategies (R2 etc.) fixed TopN=10 and never
varied concentration; same validated momentum signal direction as R2, fully
invested, no new factor stacked."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 3

def strategy_concentrated_momentum_top3(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        mom_col = f"{etf}_momentum_12m"
        if etf not in prices_until_t.columns or mom_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        mom_val = current.get(mom_col)
        if pd.notna(price_val) and pd.notna(mom_val):
            scores[etf] = mom_val
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}
# === ALLOWED ZONE END ===
