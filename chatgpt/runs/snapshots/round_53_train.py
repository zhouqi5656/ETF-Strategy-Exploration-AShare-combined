"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_monthly_two_state_percentile(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    timestamp = pd.Timestamp(prices_until_t.iloc[-1]["date"])
    month_key = timestamp.strftime("%Y-%m")
    if state.get("month_key") == month_key:
        return state.get("portfolio", {})

    records = []
    for symbol in ETFS:
        if symbol not in prices_until_t.columns:
            continue
        history = prices_until_t[symbol].dropna()
        if len(history) < 252:
            continue
        required = ("momentum_3m", "momentum_6m", "ma_ratio_20_60")
        for factor in required:
            factor_column = f"{symbol}_{factor}"
            if factor_column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {factor_column}")
        current = prices_until_t.iloc[-1]
        m3 = current.get(f"{symbol}_momentum_3m")
        m6 = current.get(f"{symbol}_momentum_6m")
        ma_ratio = current.get(f"{symbol}_ma_ratio_20_60")
        if pd.isna(m3) or pd.isna(m6) or pd.isna(ma_ratio):
            continue
        daily = history.pct_change().dropna()
        rolling_vol = daily.rolling(20, min_periods=20).std(ddof=1).dropna()
        if len(rolling_vol) < 252:
            continue
        latest_vol = float(rolling_vol.iloc[-1])
        vol_percentile = float((rolling_vol.tail(252) <= latest_vol).mean())
        recent = history.tail(60)
        recent_drawdown = float((recent / recent.cummax() - 1.0).min())
        records.append({
            "symbol": symbol,
            "m3": float(m3),
            "m6": float(m6),
            "trend": float(ma_ratio > 1.0),
            "vol_percentile": vol_percentile,
            "recent_drawdown": recent_drawdown,
        })

    table = pd.DataFrame.from_records(records)
    if table.empty:
        portfolio = {}
    else:
        attack_state = table["trend"].mean() >= 0.6 and table["vol_percentile"].median() < 0.7
        if attack_state:
            table["attack_score"] = (
                0.3 * table["m3"].rank(pct=True, method="average")
                + 0.7 * table["m6"].rank(pct=True, method="average")
            )
            n_attack = max(1, int(len(table) * 0.2))
            selected = table.nlargest(n_attack, "attack_score")["symbol"].tolist()
        else:
            n_defensive = max(1, int(len(table) * 0.5))
            selected = table.nlargest(n_defensive, "recent_drawdown")["symbol"].tolist()
        unit = min(1.0 / len(selected), MAX_SINGLE_POSITION) if selected else 0.0
        portfolio = {symbol: unit for symbol in selected}

    state["month_key"] = month_key
    state["portfolio"] = portfolio
    return portfolio
# === ALLOWED ZONE END ===
