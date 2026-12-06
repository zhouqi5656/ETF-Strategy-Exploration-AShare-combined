"""Round 19: full-universe liquidity-level weighting (absolute average traded amount, not a ratio)."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
LOOKBACK = 60

def strategy_liquidity_level_weighted(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    liquidity = {}
    for etf in ETFS:
        amt_col = f"{etf}_amount"
        price_val = current.get(etf)
        if pd.isna(price_val) or amt_col not in prices_until_t.columns:
            continue
        recent_amt = prices_until_t[amt_col].tail(LOOKBACK).mean()
        if pd.notna(recent_amt) and recent_amt > 0:
            liquidity[etf] = float(recent_amt)
    if not liquidity:
        return {}
    total = sum(liquidity.values())
    weights = {etf: min(v / total, MAX_SINGLE_POSITION) for etf, v in liquidity.items()}
    return weights
# === ALLOWED ZONE END ===
