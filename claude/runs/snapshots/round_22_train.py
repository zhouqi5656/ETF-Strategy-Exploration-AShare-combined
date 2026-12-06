"""Round 22: momentum pre-screen (top half by 12m momentum) then
global minimum-variance risk allocation within the survivors (combines R2 + R21)."""
import numpy as np
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
LOOKBACK = 120
TOP_FRACTION = 0.5

def strategy_momentum_screen_min_variance(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    scored = {}
    for etf in ETFS:
        mom_col = f"{etf}_momentum_12m"
        if etf not in prices_until_t.columns or mom_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        mom_val = current.get(mom_col)
        if pd.notna(price_val) and pd.notna(mom_val):
            scored[etf] = mom_val
    if not scored:
        return {}

    n_keep = max(2, int(round(len(scored) * TOP_FRACTION)))
    ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
    survivors = [etf for etf, _ in ranked[:n_keep]]

    window = prices_until_t[survivors].tail(LOOKBACK + 1)
    rets = window.pct_change(fill_method=None).dropna(how="all").iloc[1:]
    valid = [etf for etf in survivors if rets[etf].notna().sum() >= LOOKBACK * 0.8]
    if len(valid) < 2:
        weight = min(1.0 / len(survivors), MAX_SINGLE_POSITION)
        return {etf: weight for etf in survivors}

    rets_valid = rets[valid].dropna()
    if len(rets_valid) < 20:
        weight = min(1.0 / len(survivors), MAX_SINGLE_POSITION)
        return {etf: weight for etf in survivors}

    cov = rets_valid.cov().values
    n = len(valid)
    try:
        inv_cov = np.linalg.pinv(cov)
        ones = np.ones(n)
        raw_w = inv_cov @ ones
        raw_w = np.clip(raw_w, 0.0, None)
        total = raw_w.sum()
        if not np.isfinite(total) or total <= 0:
            weight = min(1.0 / len(survivors), MAX_SINGLE_POSITION)
            return {etf: weight for etf in survivors}
        norm_w = raw_w / total
    except np.linalg.LinAlgError:
        weight = min(1.0 / len(survivors), MAX_SINGLE_POSITION)
        return {etf: weight for etf in survivors}

    weights = {etf: float(w) for etf, w in zip(valid, norm_w)}
    capped = {etf: min(w, MAX_SINGLE_POSITION) for etf, w in weights.items()}
    cap_total = sum(capped.values())
    if cap_total <= 0:
        weight = min(1.0 / len(survivors), MAX_SINGLE_POSITION)
        return {etf: weight for etf in survivors}
    final = {etf: min(w / cap_total, MAX_SINGLE_POSITION) for etf, w in capped.items()}
    return final
# === ALLOWED ZONE END ===
