"""Round 26: portfolio-level drawdown circuit breaker using the strategy's own
equity curve (via state), distinct from R10 (asset volatility targeting),
R18 (calendar), and R23 (external benchmark trend signal)."""
import pandas as pd

from prepare import ETFS, MAX_SINGLE_POSITION


# === ALLOWED ZONE START ===
DD_TRIGGER = 0.10
DE_RISK_SCALE = 0.40

def strategy_drawdown_circuit_breaker(prices_until_t, state):
    if prices_until_t.empty:
        return {}
    current = prices_until_t.iloc[-1]
    available = [etf for etf in ETFS if pd.notna(current.get(etf))]
    if not available:
        return {}
    base_weight = min(1.0 / len(available), MAX_SINGLE_POSITION)

    portfolio_value = state.get("_portfolio_value", 1.0)
    peak = state.get("_dd_breaker_peak", portfolio_value)
    if portfolio_value > peak:
        peak = portfolio_value
    state["_dd_breaker_peak"] = peak

    drawdown = (portfolio_value / peak) - 1.0 if peak > 0 else 0.0
    scale = DE_RISK_SCALE if drawdown <= -DD_TRIGGER else 1.0

    return {etf: base_weight * scale for etf in available}
# === ALLOWED ZONE END ===
