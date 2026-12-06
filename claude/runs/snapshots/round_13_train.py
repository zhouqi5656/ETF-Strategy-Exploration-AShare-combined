"""Round 13: cross-sectional lowest downside volatility (distinct from total vol in R3) Top-K."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 10

def strategy_low_downside_vol_topk(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        dvol_col = f"{etf}_downside_volatility_60d"
        if etf not in prices_until_t.columns or dvol_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        dvol_val = current.get(dvol_col)
        if pd.notna(price_val) and pd.notna(dvol_val) and dvol_val >= 0:
            scores[etf] = dvol_val
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}
# === ALLOWED ZONE END ===
