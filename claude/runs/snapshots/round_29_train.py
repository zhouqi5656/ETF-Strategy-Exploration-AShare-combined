"""Round 29: momentum acceleration (change in 3m momentum over the trailing
~3 months), a trend-curvature signal distinct from R2/R14-R17 (which use the
level of momentum, not its rate of change)."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
LAG_DAYS = 63
TOP_N = 10

def strategy_momentum_acceleration(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    if len(prices_until_t) <= LAG_DAYS:
        return {}
    lagged = prices_until_t.iloc[-1 - LAG_DAYS]

    scores = {}
    for etf in ETFS:
        mom_col = f"{etf}_momentum_3m"
        if etf not in prices_until_t.columns or mom_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        mom_now = current.get(mom_col)
        mom_prior = lagged.get(mom_col)
        if pd.notna(price_val) and pd.notna(mom_now) and pd.notna(mom_prior):
            scores[etf] = mom_now - mom_prior
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    return {etf: weight for etf in selected}
# === ALLOWED ZONE END ===
