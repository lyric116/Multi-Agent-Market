from __future__ import annotations

from statistics import mean
from typing import Any, Dict, Mapping, Sequence


def build_indicator_snapshot(
    *,
    symbol: str,
    market: Mapping[str, Any],
    price_history: Sequence[float],
    spread_history: Sequence[float],
    recent_trades: Sequence[Any],
    recent_news: Sequence[Mapping[str, Any]],
    recent_traces: Sequence[Mapping[str, Any]],
    account_snapshots: Mapping[str, Mapping[str, Any]],
    current_step: int,
) -> Dict[str, Any]:
    prices = [float(price) for price in price_history if price is not None]
    spreads = [float(spread) for spread in spread_history if spread is not None]
    trades = list(recent_trades or [])
    news_items = list(recent_news or [])
    traces = list(recent_traces or [])

    market_indicators = _build_market_indicators(market, prices, spreads, trades)
    technical_indicators = _build_technical_indicators(prices)
    agent_indicators = _build_agent_behavior_indicators(traces, spreads)
    risk_indicators = _build_risk_indicators(
        symbol=symbol,
        current_price=market_indicators["current_price"],
        technical_indicators=technical_indicators,
        recent_trades=trades,
        account_snapshots=account_snapshots,
        risk_reject_count=agent_indicators["risk_reject_count"],
    )
    news_indicators = _build_news_indicators(
        news_items=news_items,
        trend_return=market_indicators["recent_return"],
        current_step=current_step,
    )

    return {
        "market": market_indicators,
        "technical": technical_indicators,
        "agent_behavior": agent_indicators,
        "risk": risk_indicators,
        "news": news_indicators,
    }


def _build_market_indicators(
    market: Mapping[str, Any],
    prices: Sequence[float],
    spreads: Sequence[float],
    recent_trades: Sequence[Any],
) -> Dict[str, Any]:
    current_price = _safe_float(market.get("mid_price"))
    if current_price is None:
        current_price = _safe_float(market.get("last_price"))

    recent_return = None
    volatility = 0.0
    if len(prices) >= 2:
        recent_return = _pct_change(prices[max(0, len(prices) - 5)], prices[-1])
        step_returns = [
            abs(_pct_change(previous, current))
            for previous, current in zip(prices[-5:], prices[-4:])
            if previous
        ]
        volatility = round(mean(step_returns), 4) if step_returns else 0.0

    volume = sum(int(getattr(trade, "quantity", 0) or 0) for trade in recent_trades[-5:])
    bids = market.get("bids") or []
    asks = market.get("asks") or []
    order_book_depth = sum(_extract_level_quantity(level) for level in bids[:5]) + sum(
        _extract_level_quantity(level) for level in asks[:5]
    )
    spread = _safe_float(market.get("spread"))
    spread_ratio = 0.0
    if spread is not None and current_price not in (None, 0):
        spread_ratio = round(abs(spread) / current_price, 4)

    recent_trade_direction = "neutral"
    if len(recent_trades) >= 2:
        last_price = _safe_float(getattr(recent_trades[-1], "price", None))
        prev_price = _safe_float(getattr(recent_trades[-2], "price", None))
        if last_price is not None and prev_price not in (None, 0):
            if last_price > prev_price:
                recent_trade_direction = "up"
            elif last_price < prev_price:
                recent_trade_direction = "down"
            else:
                recent_trade_direction = "flat"
    elif prices:
        recent_trade_direction = "flat"

    return {
        "current_price": current_price,
        "recent_return": recent_return,
        "volatility": volatility,
        "volume": volume,
        "spread": spread,
        "spread_ratio": spread_ratio,
        "order_book_depth": order_book_depth,
        "recent_trade_direction": recent_trade_direction,
        "price_samples": len(prices),
        "spread_samples": len(spreads),
    }


def _build_technical_indicators(prices: Sequence[float]) -> Dict[str, Any]:
    short_ma = _moving_average(prices, 3)
    long_ma = _moving_average(prices, 5)
    momentum = _pct_change(prices[max(0, len(prices) - 5)], prices[-1]) if len(prices) >= 2 else None
    rsi = _simple_rsi(prices[-6:])
    drawdown = _max_drawdown(prices)
    range_ratio = 0.0
    breakout_signal = "range"

    if len(prices) >= 2 and prices[-1] != 0:
        range_ratio = round((max(prices[-5:]) - min(prices[-5:])) / prices[-1], 4)

    if len(prices) >= 3:
        previous_window = prices[-5:-1] or prices[:-1]
        if previous_window:
            if prices[-1] > max(previous_window):
                breakout_signal = "up_breakout"
            elif prices[-1] < min(previous_window):
                breakout_signal = "down_breakdown"

    return {
        "short_ma": short_ma,
        "long_ma": long_ma,
        "momentum": momentum,
        "rsi": rsi,
        "breakout_signal": breakout_signal,
        "drawdown": drawdown,
        "range_ratio": range_ratio,
    }


def _build_agent_behavior_indicators(
    recent_traces: Sequence[Mapping[str, Any]],
    spreads: Sequence[float],
) -> Dict[str, Any]:
    buy_count = 0
    sell_count = 0
    hold_count = 0
    risk_reject_count = 0
    llm_last_action = "n/a"
    rule_last_action = "n/a"

    for trace in recent_traces:
        agent_type = str(trace.get("agent_type") or "")
        final_action = str(trace.get("final_action") or "unknown")

        if agent_type in {"StrategyAgent", "NewsAgent", "EvaluatorAgent"}:
            llm_last_action = final_action
        if agent_type == "RiskAgent":
            rule_last_action = final_action

        if final_action in {"hold", "advice_only", "advisor_data_insufficient"}:
            hold_count += 1

        parsed_action = trace.get("parsed_action") or {}
        side = str(parsed_action.get("side") or "").lower()
        if side == "buy":
            buy_count += 1
        elif side == "sell":
            sell_count += 1

        if final_action == "risk_reject":
            risk_reject_count += 1

    spread_widening = False
    if len(spreads) >= 2:
        previous_avg = mean(spreads[:-1]) if len(spreads) > 1 else spreads[0]
        if previous_avg > 0 and spreads[-1] > previous_avg * 1.2:
            spread_widening = True

    return {
        "buy_agent_count": buy_count,
        "sell_agent_count": sell_count,
        "hold_agent_count": hold_count,
        "llm_last_action": llm_last_action,
        "rule_last_action": rule_last_action,
        "market_maker_spread_widening": spread_widening,
        "risk_reject_count": risk_reject_count,
    }


def _build_risk_indicators(
    *,
    symbol: str,
    current_price: float | None,
    technical_indicators: Mapping[str, Any],
    recent_trades: Sequence[Any],
    account_snapshots: Mapping[str, Mapping[str, Any]],
    risk_reject_count: int,
) -> Dict[str, Any]:
    total_cash = 0.0
    total_portfolio = 0.0
    symbol_position_value = 0.0
    for snapshot in account_snapshots.values():
        total_cash += float(snapshot.get("cash", 0.0) or 0.0)
        total_portfolio += float(snapshot.get("portfolio_value", 0.0) or 0.0)
        if current_price is None:
            continue
        positions = snapshot.get("positions", {}) or {}
        symbol_position_value += abs(float(positions.get(symbol, 0) or 0.0)) * current_price

    cash_ratio = 1.0 if total_portfolio <= 0 else round(total_cash / total_portfolio, 4)
    position_concentration = (
        0.0
        if total_portfolio <= 0
        else round(min(1.0, symbol_position_value / total_portfolio), 4)
    )

    trade_quantities = [int(getattr(trade, "quantity", 0) or 0) for trade in recent_trades]
    abnormal_trade_flag = False
    if len(trade_quantities) >= 3:
        baseline = mean(trade_quantities[:-1]) if len(trade_quantities) > 1 else trade_quantities[0]
        if baseline > 0 and trade_quantities[-1] > baseline * 2:
            abnormal_trade_flag = True

    high_volatility = bool((technical_indicators.get("range_ratio") or 0.0) >= 0.03)
    max_drawdown = float(technical_indicators.get("drawdown") or 0.0)

    return {
        "max_drawdown": max_drawdown,
        "position_concentration": position_concentration,
        "cash_ratio": cash_ratio,
        "high_volatility": high_volatility,
        "abnormal_trade_flag": abnormal_trade_flag,
        "risk_triggered": bool(risk_reject_count > 0 or abnormal_trade_flag or high_volatility),
    }


def _build_news_indicators(
    *,
    news_items: Sequence[Mapping[str, Any]],
    trend_return: float | None,
    current_step: int,
) -> Dict[str, Any]:
    if not news_items:
        return {
            "news_sentiment": "neutral",
            "news_intensity": 0.0,
            "news_type": "none",
            "news_decay": 0.0,
            "news_price_alignment": "unknown",
        }

    latest_news = news_items[-1]
    change_pct = float(latest_news.get("change_pct", 0.0) or 0.0)
    latest_step = int(latest_news.get("step", current_step) or current_step)
    age = max(0, current_step - latest_step)
    news_decay = round(1 / (1 + age), 4)

    sentiment = "neutral"
    if change_pct > 0.2:
        sentiment = "positive"
    elif change_pct < -0.2:
        sentiment = "negative"

    news_type = "routine_update"
    if abs(change_pct) >= 2.5:
        news_type = "extreme_repricing"
    elif "财报" in str(latest_news.get("news", "")):
        news_type = "earnings_reaction"

    alignment = "unknown"
    if trend_return is not None:
        if trend_return > 0 and sentiment == "positive":
            alignment = "aligned"
        elif trend_return < 0 and sentiment == "negative":
            alignment = "aligned"
        elif trend_return == 0 or sentiment == "neutral":
            alignment = "mixed"
        else:
            alignment = "divergent"

    return {
        "news_sentiment": sentiment,
        "news_intensity": round(abs(change_pct) / 100, 4),
        "news_type": news_type,
        "news_decay": news_decay,
        "news_price_alignment": alignment,
    }


def _extract_level_quantity(level: Any) -> float:
    if isinstance(level, (list, tuple)) and len(level) >= 2:
        return float(level[1] or 0.0)
    if isinstance(level, Mapping):
        return float(level.get("quantity", 0.0) or 0.0)
    return 0.0


def _moving_average(values: Sequence[float], window: int) -> float | None:
    if not values:
        return None
    sample = list(values[-window:]) if len(values) >= window else list(values)
    return round(mean(sample), 4)


def _simple_rsi(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    gains = []
    losses = []
    for previous, current in zip(values, values[1:]):
        delta = current - previous
        if delta > 0:
            gains.append(delta)
        elif delta < 0:
            losses.append(abs(delta))
    average_gain = mean(gains) if gains else 0.0
    average_loss = mean(losses) if losses else 0.0
    if average_loss == 0:
        return 100.0 if average_gain > 0 else 50.0
    rs = average_gain / average_loss
    return round(100 - (100 / (1 + rs)), 4)


def _max_drawdown(values: Sequence[float]) -> float:
    peak = None
    max_drawdown = 0.0
    for value in values:
        if peak is None or value > peak:
            peak = value
        if peak:
            drawdown = (peak - value) / peak
            if drawdown > max_drawdown:
                max_drawdown = drawdown
    return round(max_drawdown, 4)


def _pct_change(start: float, end: float) -> float:
    if not start:
        return 0.0
    return (float(end) - float(start)) / float(start)


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
