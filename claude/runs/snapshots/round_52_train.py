"""Round 52: breadth-gated regime switch, regime signal upgraded from a
single momentum-breadth condition to a momentum-breadth AND volatility-
structure dual confirmation. Attack leg unchanged from R44 (12m momentum
Top5). Defensive leg unchanged from R44 (lowest 20d volatility Top5).
Regime signal: bull requires BOTH (a) R44's original condition -- >=50%
of tradable ETFs have positive 6m momentum, AND (b) a market-wide
volatility-structure confirmation -- the cross-sectional average 20d
volatility across all tradable ETFs (a formula-based broad-market proxy,
not any single named index/ETF) is at or below its own trailing 120-day
rolling median (i.e. current systemic volatility is not elevated versus
its recent self-history; a relative, self-referential threshold, not an
arbitrary constant). If either condition fails, defensive leg is held.
Single-variable test: does adding a volatility-structure confirmation to
R44's momentum-breadth regime signal reduce false bull signals and raise
pooled CAGR / improve MaxDD vs. R44. Monthly rebalance, always fully
invested."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
TOP_N = 5
BREADTH_THRESHOLD = 0.5
VOL_HISTORY_WINDOW = 120


def _risk_on_momentum_12m(prices_until_t, current):
    scores = {}
    for etf in ETFS:
        col = f"{etf}_momentum_12m"
        if etf not in prices_until_t.columns or col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        val = current.get(col)
        if pd.notna(price_val) and pd.notna(val):
            scores[etf] = float(val)
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _risk_off_low_vol(prices_until_t, current):
    scores = {}
    for etf in ETFS:
        vol_col = f"{etf}_volatility_20d"
        if etf not in prices_until_t.columns or vol_col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        vol_val = current.get(vol_col)
        if pd.notna(price_val) and pd.notna(vol_val) and vol_val > 0:
            scores[etf] = float(vol_val)
    if not scores:
        return {}
    ranked = sorted(scores.items(), key=lambda kv: kv[1])
    selected = [etf for etf, _ in ranked[:min(TOP_N, len(ranked))]]
    if not selected:
        return {}
    w = 1.0 / len(selected)
    return {etf: w for etf in selected}


def _market_avg_volatility_series(prices_until_t):
    """Formula-based broad-market volatility proxy: cross-sectional mean of
    each ETF's own 20d volatility factor, at every historical date. Not
    tied to any single named index/ETF."""
    vol_cols = [f"{etf}_volatility_20d" for etf in ETFS if f"{etf}_volatility_20d" in prices_until_t.columns]
    if not vol_cols:
        return pd.Series(dtype=float)
    return prices_until_t[vol_cols].mean(axis=1, skipna=True)


def _compute_target_weights(prices_until_t):
    current = prices_until_t.iloc[-1]
    mom6 = {}
    for etf in ETFS:
        col = f"{etf}_momentum_6m"
        if etf not in prices_until_t.columns or col not in prices_until_t.columns:
            continue
        price_val = current.get(etf)
        val = current.get(col)
        if pd.notna(price_val) and pd.notna(val):
            mom6[etf] = float(val)
    if not mom6:
        return {}
    breadth = sum(1 for v in mom6.values() if v > 0) / len(mom6)
    momentum_bull = breadth >= BREADTH_THRESHOLD

    vol_series = _market_avg_volatility_series(prices_until_t)
    vol_series = vol_series.dropna()
    vol_structure_healthy = False
    if len(vol_series) >= 2:
        window = vol_series.iloc[-VOL_HISTORY_WINDOW:] if len(vol_series) >= VOL_HISTORY_WINDOW else vol_series
        rolling_median = window.median()
        current_vol = vol_series.iloc[-1]
        if pd.notna(current_vol) and pd.notna(rolling_median):
            vol_structure_healthy = current_vol <= rolling_median

    if momentum_bull and vol_structure_healthy:
        combined = _risk_on_momentum_12m(prices_until_t, current)
    else:
        combined = _risk_off_low_vol(prices_until_t, current)

    if not combined:
        return {}
    capped = {etf: min(w, MAX_SINGLE_POSITION) for etf, w in combined.items()}
    return capped


def strategy_breadth_vol_dual_confirm_regime_monthly(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    signal_date = current.get("date")
    month_key = None
    if pd.notna(signal_date):
        ts = pd.Timestamp(signal_date)
        month_key = (ts.year, ts.month)

    if month_key is not None and month_key != state.get("_rebalance_month"):
        new_weights = _compute_target_weights(prices_until_t)
        state["_rebalance_month"] = month_key
        state["_target_weights"] = new_weights
        return new_weights

    return state.get("_target_weights", {})
# === ALLOWED ZONE END ===
