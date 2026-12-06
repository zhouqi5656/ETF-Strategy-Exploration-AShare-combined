"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_momentum_inverse_vol(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    row = prices_until_t.iloc[-1]
    date = pd.Timestamp(row["date"])
    month_key = (date.year, date.month)
    if state.get("month_key") == month_key:
        return state.get("weights", {})
    signals = {}
    risks = {}
    for etf in ETFS:
        if etf not in prices_until_t.columns:
            continue
        mom_col = f"{etf}_momentum_12m"
        vol_col = f"{etf}_volatility_20d"
        for factor_col in (mom_col, vol_col):
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        mom = row.get(mom_col)
        vol = row.get(vol_col)
        if pd.notna(row.get(etf)) and pd.notna(mom) and pd.notna(vol) and float(vol) > 0.0:
            signals[etf] = float(mom)
            risks[etf] = float(vol)
    selected = sorted(signals, key=signals.get, reverse=True)[:5]
    inverse = {etf: 1.0 / risks[etf] for etf in selected}
    total = sum(inverse.values())
    weights = ({etf: value / total for etf, value in inverse.items()} if total > 0.0 else {})
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
