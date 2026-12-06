"""Round 32: overnight gap reversal. Uses the close-to-open gap component
specifically (not close-to-close like R4's 5-day reversal), isolating the
overnight return segment as its own signal."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
GAP_LOOKBACK = 10
TOP_N = 10

def strategy_overnight_gap_reversal(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    scores = {}
    for etf in ETFS:
        open_col = f"{etf}_open"
        if etf not in prices_until_t.columns or open_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        if pd.isna(price_val):
            continue
        closes = prices_until_t[etf].tail(GAP_LOOKBACK + 1)
        opens = prices_until_t[open_col].tail(GAP_LOOKBACK + 1)
        if len(closes) < GAP_LOOKBACK + 1:
            continue
        prev_close = closes.shift(1).iloc[1:]
        gap = (opens.iloc[1:] - prev_close) / prev_close
        gap = gap.replace([float("inf"), float("-inf")], pd.NA).dropna()
        if len(gap) < GAP_LOOKBACK * 0.7:
            continue
        avg_gap = gap.mean()
        if pd.notna(avg_gap):
            scores[etf] = -avg_gap
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}
# === ALLOWED ZONE END ===
