"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_trend_quality_with_crash_filter(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    last_row = prices_until_t.iloc[-1]
    quality = {}
    for etf in ETFS:
        momentum_column = f"{etf}_momentum_6m"
        drawdown_column = f"{etf}_drawdown_from_high_120d"
        required_columns = (etf, momentum_column, drawdown_column)
        presence = tuple(column in last_row.index for column in required_columns)
        if any(presence) and not all(presence):
            raise KeyError(
                f"Incomplete columns for {etf}: "
                f"price={presence[0]}, momentum_6m={presence[1]}, "
                f"drawdown_120d={presence[2]}"
            )
        if not all(presence) or pd.isna(last_row[etf]):
            continue
        momentum = float(last_row[momentum_column])
        drawdown = float(last_row[drawdown_column])
        if momentum <= 0.0 or drawdown <= -0.20:
            continue

        price_path = prices_until_t.loc[:, etf].dropna().tail(127)
        if len(price_path) < 127 or (price_path <= 0.0).any():
            continue
        daily_change = price_path.pct_change(fill_method=None).iloc[1:]
        path_noise = float(daily_change.abs().mean())
        if path_noise <= 0.0:
            continue
        quality[etf] = momentum / path_noise

    selected = sorted(quality, key=quality.get, reverse=True)[:5]
    if not selected:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    weights = {etf: weight for etf in selected}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
