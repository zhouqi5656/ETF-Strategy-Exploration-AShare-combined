"""Auto-created Round 1 starter; edit only the ALLOWED ZONE."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
def strategy_balanced_trend_and_defensive_momentum(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    latest = pd.Timestamp(prices_until_t["date"].iloc[-1])
    month_key = (latest.year, latest.month)
    if state.get("month_key") == month_key:
        return state["weights"]

    trend_scores = {}
    defensive_candidates = []
    last_row = prices_until_t.iloc[-1]
    for etf in ETFS:
        factor_columns = (
            f"{etf}_momentum_3m",
            f"{etf}_momentum_6m",
            f"{etf}_volatility_20d",
        )
        has_price = etf in last_row.index
        has_factors = all(column in last_row.index for column in factor_columns)
        if has_price != has_factors:
            raise KeyError(
                f"Price/factor column mismatch for {etf}: price={has_price}, "
                f"factors={has_factors}"
            )
        if not has_price:
            continue
        if pd.isna(last_row[etf]):
            continue
        short_momentum = last_row[factor_columns[0]]
        medium_momentum = last_row[factor_columns[1]]
        volatility = last_row[factor_columns[2]]
        if not (
            pd.api.types.is_number(short_momentum)
            and pd.api.types.is_number(medium_momentum)
            and pd.api.types.is_number(volatility)
        ):
            continue
        short_momentum = float(short_momentum)
        medium_momentum = float(medium_momentum)
        volatility = float(volatility)
        if (
            short_momentum > 0.0
            and medium_momentum > 0.0
            and volatility > 0.0
        ):
            trend_scores[etf] = medium_momentum
            defensive_candidates.append((volatility, etf))

    trend_selected = sorted(
        trend_scores, key=trend_scores.get, reverse=True
    )[:3]
    defensive_selected = [etf for _, etf in sorted(defensive_candidates)[:5]]
    weights = {}
    if trend_selected:
        trend_weight = 0.5 / len(trend_selected)
        for etf in trend_selected:
            weights[etf] = weights.get(etf, 0.0) + trend_weight
    if defensive_selected:
        defensive_weight = 0.5 / len(defensive_selected)
        for etf in defensive_selected:
            weights[etf] = weights.get(etf, 0.0) + defensive_weight
    if not weights:
        state["month_key"] = month_key
        state["weights"] = {}
        return {}
    state["month_key"] = month_key
    state["weights"] = weights
    return weights
# === ALLOWED ZONE END ===
