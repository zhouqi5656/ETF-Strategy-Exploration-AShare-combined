"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_breadth_regime_switch(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    last_row = prices_until_t.iloc[-1]
    tradable = []
    for etf in ETFS:
        momentum_column = f"{etf}_momentum_6m"
        volatility_column = f"{etf}_volatility_20d"
        has_price = etf in last_row.index
        has_momentum = momentum_column in last_row.index
        has_volatility = volatility_column in last_row.index
        if has_price != has_momentum or has_price != has_volatility:
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"momentum_6m={has_momentum}, volatility_20d={has_volatility}"
            )
        if not has_price:
            continue
        if pd.isna(last_row[etf]):
            continue
        momentum = last_row[momentum_column]
        volatility = last_row[volatility_column]
        if pd.isna(momentum) or pd.isna(volatility):
            continue
        tradable.append((etf, float(momentum), float(volatility)))

    if not tradable:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}

    positive_share = sum(momentum > 0.0 for _, momentum, _ in tradable) / len(tradable)
    if positive_share >= 0.5:
        eligible = [item for item in tradable if item[1] > 0.0]
        selected = [
            item[0] for item in sorted(eligible, key=lambda item: item[1], reverse=True)[:3]
        ]
        state["regime"] = "momentum"
    else:
        selected = [
            item[0] for item in sorted(tradable, key=lambda item: item[2])[:5]
        ]
        state["regime"] = "defensive"

    weight = min(1.0 / len(selected), MAX_SINGLE_POSITION)
    weights = {etf: weight for etf in selected}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
