"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_concentrated_two_horizon_regime(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = prices_until_t.iloc[-1]
    stamp = pd.Timestamp(latest["date"])
    key = (stamp.year, stamp.month)
    if key == state.get("key"):
        return state.get("weights", {})

    trend_flags = []
    volatility_states = []
    momentum = []
    defensive = []
    for symbol in ETFS:
        if symbol not in prices_until_t.columns:
            continue
        history = prices_until_t[symbol].dropna()
        if len(history) < 252:
            continue
        factor_columns = (f"{symbol}_momentum_3m", f"{symbol}_momentum_6m")
        for column in factor_columns:
            if column not in prices_until_t.columns:
                raise KeyError(f"required factor missing: {column}")
        m3 = latest.get(factor_columns[0])
        m6 = latest.get(factor_columns[1])
        if pd.isna(m3) or pd.isna(m6):
            continue
        trend_flags.append(float(history.tail(20).mean() > history.tail(60).mean()))
        changes = history.pct_change().dropna()
        vol = changes.rolling(20, min_periods=20).std(ddof=1).dropna()
        if len(vol) < 252:
            continue
        current = float(vol.iloc[-1])
        volatility_states.append(float((vol.tail(252) <= current).mean()))
        momentum.append((symbol, float(m3), float(m6)))
        path = history.tail(60)
        defensive.append((symbol, float((path / path.cummax() - 1.0).min())))

    if not momentum:
        weights = {}
    else:
        attack = (sum(trend_flags) / len(trend_flags) >= 0.6 and
                  pd.Series(volatility_states).median() < 0.7)
        if attack:
            short_rank = pd.Series([x[1] for x in momentum]).rank(pct=True, method="average")
            medium_rank = pd.Series([x[2] for x in momentum]).rank(pct=True, method="average")
            scored = [(momentum[i][0], 0.3 * short_rank.iloc[i] + 0.7 * medium_rank.iloc[i])
                      for i in range(len(momentum))]
            scored.sort(key=lambda pair: pair[1], reverse=True)
            selected = [pair[0] for pair in scored[:max(1, min(3, len(scored)))]]
        else:
            defensive.sort(key=lambda pair: pair[1], reverse=True)
            selected = [pair[0] for pair in defensive[:max(1, (len(defensive) + 1) // 2)]]
        unit = min(1.0 / len(selected), MAX_SINGLE_POSITION) if selected else 0.0
        weights = {symbol: unit for symbol in selected}

    state["key"] = key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
