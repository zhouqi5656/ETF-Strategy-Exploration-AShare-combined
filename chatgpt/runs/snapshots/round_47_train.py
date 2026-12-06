"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_volatility_penalized_regime_rotation(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    signal_date = pd.Timestamp(prices_until_t.iloc[-1]["date"])
    cycle = (signal_date.year, signal_date.month)
    if cycle == state.get("cycle"):
        return state.get("portfolio", {})

    observations = []
    for symbol in ETFS:
        if symbol not in prices_until_t.columns:
            continue
        series = prices_until_t[symbol].dropna()
        if len(series) < 252:
            continue
        changes = series.pct_change().dropna()
        vol20 = changes.rolling(20).std(ddof=1).dropna()
        if len(vol20) < 252:
            continue
        ma_signal = float(series.tail(20).mean() > series.tail(60).mean())
        latest_vol = float(vol20.iloc[-1])
        vol_percentile = float((vol20.tail(252) <= latest_vol).mean())
        mom3_col = f"{symbol}_momentum_3m"
        mom6_col = f"{symbol}_momentum_6m"
        for factor_col in (mom3_col, mom6_col):
            if factor_col not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_col}")
        m3 = prices_until_t.iloc[-1].get(mom3_col)
        m6 = prices_until_t.iloc[-1].get(mom6_col)
        recent_path = series.tail(60)
        path_dd = float((recent_path / recent_path.cummax() - 1.0).min())
        if pd.notna(m3) and pd.notna(m6):
            observations.append({
                "symbol": symbol,
                "trend": ma_signal,
                "vol_state": vol_percentile,
                "vol": latest_vol,
                "m3": float(m3),
                "m6": float(m6),
                "path_dd": path_dd,
            })

    table = pd.DataFrame(observations)
    if table.empty:
        portfolio = {}
    else:
        attack_state = (table["trend"].mean() >= 0.6 and table["vol_state"].median() < 0.7)
        if attack_state:
            table["score"] = (
                0.3 * table["m3"].rank(pct=True, method="average")
                + 0.7 * table["m6"].rank(pct=True, method="average")
                - table["vol"].rank(pct=True, method="average")
            )
            chosen = table.nlargest(3, "score")["symbol"].tolist()
        else:
            chosen = table.nlargest(max(1, (len(table) + 1) // 2), "path_dd")["symbol"].tolist()
        unit = min(1.0 / len(chosen), MAX_SINGLE_POSITION) if chosen else 0.0
        portfolio = {symbol: unit for symbol in chosen}

    state["cycle"] = cycle
    state["portfolio"] = portfolio
    return portfolio
# === ALLOWED ZONE END ===
