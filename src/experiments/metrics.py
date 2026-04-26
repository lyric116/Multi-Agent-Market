from __future__ import annotations

from collections import Counter, defaultdict, deque
from statistics import mean, pstdev
from typing import Any, Deque, Dict, Iterable, Mapping, Sequence

from .config import ExperimentConfig

BUY_ADVISOR_ACTIONS = {"买入", "加仓"}
SELL_ADVISOR_ACTIONS = {"卖出", "减仓"}
HOLD_ADVISOR_ACTIONS = {"观望"}
TRACE_HOLD_ACTIONS = {"hold", "advice_only", "advisor_data_insufficient"}
HIGH_CONFIDENCE_THRESHOLD = 60
ADVISOR_FORWARD_WINDOW = 3


def build_experiment_metrics(
    *,
    config: ExperimentConfig,
    snapshots: Sequence[Mapping[str, Any]],
    order_intents: Sequence[Mapping[str, Any]],
    order_acks: Sequence[Mapping[str, Any]],
    trade_events: Sequence[Mapping[str, Any]],
    risk_events: Sequence[Mapping[str, Any]],
    advisor_history: Sequence[Mapping[str, Any]],
    trace_history: Sequence[Mapping[str, Any]],
    final_accounts: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    agent_ids = sorted(final_accounts.keys())
    initial_positions = _build_initial_positions(config, agent_ids)
    first_prices = _snapshot_numeric_map(snapshots[0].get("prices", {})) if snapshots else {}
    last_prices = _snapshot_numeric_map(snapshots[-1].get("prices", {})) if snapshots else {}

    returns_metrics = _build_returns_metrics(
        config=config,
        agent_ids=agent_ids,
        initial_positions=initial_positions,
        first_prices=first_prices,
        last_prices=last_prices,
        final_accounts=final_accounts,
    )
    risk_metrics = _build_risk_metrics(
        agent_ids=agent_ids,
        snapshots=snapshots,
        initial_assets=returns_metrics["per_agent_initial_assets"],
        final_accounts=final_accounts,
        last_prices=last_prices,
        trade_events=trade_events,
    )
    trading_metrics = _build_trading_metrics(
        agent_ids=agent_ids,
        order_intents=order_intents,
        order_acks=order_acks,
        trade_events=trade_events,
        risk_events=risk_events,
        trace_history=trace_history,
        initial_assets=returns_metrics["per_agent_initial_assets"],
    )
    market_quality_metrics = _build_market_quality_metrics(snapshots)
    risk_control_metrics = _build_risk_control_metrics(
        config=config,
        order_intents=order_intents,
        risk_events=risk_events,
        returns_metrics=returns_metrics,
        risk_metrics=risk_metrics,
    )
    advisor_metrics = _build_advisor_metrics(
        enabled=config.enable_advisor_agent,
        advisor_history=advisor_history,
        snapshots=snapshots,
    )

    return {
        "returns": returns_metrics["report"],
        "risk": risk_metrics,
        "trading_behavior": trading_metrics,
        "market_quality": market_quality_metrics,
        "risk_controls": risk_control_metrics,
        "advisor": advisor_metrics,
    }


def _build_returns_metrics(
    *,
    config: ExperimentConfig,
    agent_ids: Sequence[str],
    initial_positions: Mapping[str, Mapping[str, int]],
    first_prices: Mapping[str, float],
    last_prices: Mapping[str, float],
    final_accounts: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    per_agent_initial_assets: Dict[str, float] = {}
    per_agent_report: Dict[str, Dict[str, Any]] = {}

    for agent_id in agent_ids:
        cash_start = float(config.initial_cash)
        positions_start = dict(initial_positions.get(agent_id, {}))
        positions_end = {
            str(symbol): int(quantity or 0)
            for symbol, quantity in (final_accounts.get(agent_id, {}).get("positions", {}) or {}).items()
        }
        cash_end = float(final_accounts.get(agent_id, {}).get("cash", cash_start) or cash_start)
        position_value_start = _position_value(positions_start, first_prices)
        position_value_end = _position_value(positions_end, last_prices)
        initial_assets = cash_start + position_value_start
        final_assets = float(
            final_accounts.get(agent_id, {}).get("portfolio_value", cash_end + position_value_end)
            or (cash_end + position_value_end)
        )
        total_return = 0.0 if initial_assets <= 0 else (final_assets - initial_assets) / initial_assets

        position_changes = {
            symbol: int(positions_end.get(symbol, 0) - positions_start.get(symbol, 0))
            for symbol in sorted(set(positions_start) | set(positions_end))
        }

        per_agent_initial_assets[agent_id] = round(initial_assets, 4)
        per_agent_report[agent_id] = {
            "initial_assets": round(initial_assets, 4),
            "final_assets": round(final_assets, 4),
            "total_return": round(total_return, 4),
            "total_return_pct": round(total_return * 100, 4),
            "cash_start": round(cash_start, 4),
            "cash_end": round(cash_end, 4),
            "cash_change": round(cash_end - cash_start, 4),
            "position_value_start": round(position_value_start, 4),
            "position_value_end": round(position_value_end, 4),
            "position_value_change": round(position_value_end - position_value_start, 4),
            "positions_start": positions_start,
            "positions_end": positions_end,
            "position_changes": position_changes,
        }

    initial_assets_total = round(sum(per_agent_initial_assets.values()), 4)
    final_assets_total = round(
        sum(
            float(final_accounts.get(agent_id, {}).get("portfolio_value", 0.0) or 0.0)
            for agent_id in agent_ids
        ),
        4,
    )
    total_return = (
        0.0
        if initial_assets_total <= 0
        else (final_assets_total - initial_assets_total) / initial_assets_total
    )

    return {
        "per_agent_initial_assets": per_agent_initial_assets,
        "report": {
            "initial_assets": initial_assets_total,
            "final_assets": final_assets_total,
            "total_return": round(total_return, 4),
            "total_return_pct": round(total_return * 100, 4),
            "per_agent": per_agent_report,
        },
    }


def _build_risk_metrics(
    *,
    agent_ids: Sequence[str],
    snapshots: Sequence[Mapping[str, Any]],
    initial_assets: Mapping[str, float],
    final_accounts: Mapping[str, Mapping[str, Any]],
    last_prices: Mapping[str, float],
    trade_events: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    portfolio_series_by_agent = {
        agent_id: _build_agent_value_series(agent_id, snapshots, float(initial_assets.get(agent_id, 0.0)))
        for agent_id in agent_ids
    }
    per_agent_losses = _estimate_trade_losses_by_agent(trade_events, last_prices)

    overall_series: list[float] = []
    series_length = max((len(series) for series in portfolio_series_by_agent.values()), default=0)
    for index in range(series_length):
        overall_series.append(
            sum(series[index] for series in portfolio_series_by_agent.values() if index < len(series))
        )

    per_agent: Dict[str, Dict[str, Any]] = {}
    for agent_id in agent_ids:
        series = portfolio_series_by_agent[agent_id]
        final_positions = final_accounts.get(agent_id, {}).get("positions", {}) or {}
        final_value = float(final_accounts.get(agent_id, {}).get("portfolio_value", 0.0) or 0.0)
        per_agent[agent_id] = {
            "max_drawdown": _max_drawdown(series),
            "volatility": _return_volatility(series),
            "simple_sharpe": _simple_sharpe(series),
            "max_single_trade_loss": _max_loss(per_agent_losses.get(agent_id, [])),
            "position_concentration": _position_concentration(final_positions, last_prices, final_value),
        }

    total_final_value = sum(
        float(account.get("portfolio_value", 0.0) or 0.0)
        for account in final_accounts.values()
    )
    overall_positions: Dict[str, int] = defaultdict(int)
    for account in final_accounts.values():
        for symbol, quantity in (account.get("positions", {}) or {}).items():
            overall_positions[str(symbol)] += int(quantity or 0)

    return {
        "max_drawdown": _max_drawdown(overall_series),
        "volatility": _return_volatility(overall_series),
        "simple_sharpe": _simple_sharpe(overall_series),
        "max_single_trade_loss": _max_loss(
            [loss for losses in per_agent_losses.values() for loss in losses]
        ),
        "position_concentration": _position_concentration(
            overall_positions,
            last_prices,
            total_final_value,
        ),
        "per_agent": per_agent,
    }


def _build_trading_metrics(
    *,
    agent_ids: Sequence[str],
    order_intents: Sequence[Mapping[str, Any]],
    order_acks: Sequence[Mapping[str, Any]],
    trade_events: Sequence[Mapping[str, Any]],
    risk_events: Sequence[Mapping[str, Any]],
    trace_history: Sequence[Mapping[str, Any]],
    initial_assets: Mapping[str, float],
) -> Dict[str, Any]:
    per_agent: Dict[str, Dict[str, Any]] = {
        agent_id: {
            "orders": 0,
            "accepted_orders": 0,
            "filled_orders": 0,
            "unfilled_orders": 0,
            "resting_orders": 0,
            "rejected_orders": 0,
            "buy_orders": 0,
            "sell_orders": 0,
            "hold_decisions": 0,
            "trade_count": 0,
            "turnover": 0.0,
            "avg_holding_period": 0.0,
        }
        for agent_id in agent_ids
    }

    total_buy_orders = 0
    total_sell_orders = 0
    for payload in order_intents:
        agent_id = str(payload.get("agent_id") or "")
        stats = per_agent.setdefault(agent_id, _blank_trading_agent_stats())
        stats["orders"] += 1
        side = str(payload.get("side") or "").lower()
        if side == "buy":
            total_buy_orders += 1
            stats["buy_orders"] += 1
        elif side == "sell":
            total_sell_orders += 1
            stats["sell_orders"] += 1

    filled_orders = 0
    unfilled_orders = 0
    resting_orders = 0
    for payload in order_acks:
        agent_id = str(payload.get("agent_id") or "")
        stats = per_agent.setdefault(agent_id, _blank_trading_agent_stats())
        stats["accepted_orders"] += 1
        filled_quantity = int(payload.get("filled_quantity", 0) or 0)
        remaining_quantity = int(payload.get("remaining_quantity", 0) or 0)
        if filled_quantity > 0:
            filled_orders += 1
            stats["filled_orders"] += 1
        if filled_quantity == 0:
            unfilled_orders += 1
            stats["unfilled_orders"] += 1
        if remaining_quantity > 0:
            resting_orders += 1
            stats["resting_orders"] += 1

    for payload in risk_events:
        agent_id = str(payload.get("agent_id") or "")
        stats = per_agent.setdefault(agent_id, _blank_trading_agent_stats())
        stats["rejected_orders"] += 1

    hold_decisions = 0
    for trace in trace_history:
        final_action = str(trace.get("final_action") or "")
        if final_action not in TRACE_HOLD_ACTIONS:
            continue
        hold_decisions += 1
        agent_id = str(trace.get("agent_id") or "")
        if agent_id in per_agent:
            per_agent[agent_id]["hold_decisions"] += 1

    total_trade_notional = 0.0
    holding_stats = _estimate_holding_periods(trade_events)
    for payload in trade_events:
        quantity = int(payload.get("quantity", 0) or 0)
        price = float(payload.get("price", 0.0) or 0.0)
        notional = price * quantity
        total_trade_notional += notional

        buyer_id = str(payload.get("buyer_id") or "")
        seller_id = str(payload.get("seller_id") or "")
        if buyer_id in per_agent:
            per_agent[buyer_id]["trade_count"] += 1
            per_agent[buyer_id]["turnover"] += notional
        if seller_id in per_agent:
            per_agent[seller_id]["trade_count"] += 1
            per_agent[seller_id]["turnover"] += notional

    total_holding_duration = 0.0
    total_holding_quantity = 0
    for agent_id, stats in per_agent.items():
        qty = holding_stats["per_agent_closed_quantity"].get(agent_id, 0)
        total_holding_duration += holding_stats["per_agent_duration_sum"].get(agent_id, 0.0)
        total_holding_quantity += qty
        initial_asset = float(initial_assets.get(agent_id, 0.0) or 0.0)
        stats["turnover"] = round(
            0.0 if initial_asset <= 0 else stats["turnover"] / initial_asset,
            4,
        )
        stats["avg_holding_period"] = round(
            0.0
            if qty <= 0
            else holding_stats["per_agent_duration_sum"].get(agent_id, 0.0) / qty,
            4,
        )

    total_initial_assets = sum(float(initial_assets.get(agent_id, 0.0) or 0.0) for agent_id in agent_ids)
    return {
        "total_orders": len(order_intents),
        "accepted_orders": len(order_acks),
        "filled_orders": filled_orders,
        "unfilled_orders": unfilled_orders,
        "resting_orders": resting_orders,
        "rejected_orders": len(risk_events),
        "buy_orders": total_buy_orders,
        "sell_orders": total_sell_orders,
        "hold_decisions": hold_decisions,
        "total_trades": len(trade_events),
        "turnover": round(
            0.0 if total_initial_assets <= 0 else total_trade_notional / total_initial_assets,
            4,
        ),
        "avg_holding_period": round(
            0.0 if total_holding_quantity <= 0 else total_holding_duration / total_holding_quantity,
            4,
        ),
        "per_agent": per_agent,
    }


def _build_market_quality_metrics(
    snapshots: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    per_symbol_series: Dict[str, Dict[str, list[float]]] = defaultdict(
        lambda: {"prices": [], "spreads": [], "volumes": [], "depths": []}
    )

    for snapshot in snapshots:
        for symbol, price in _snapshot_numeric_map(snapshot.get("prices", {})).items():
            per_symbol_series[symbol]["prices"].append(price)
        for symbol, spread in _snapshot_numeric_map(snapshot.get("spreads", {})).items():
            per_symbol_series[symbol]["spreads"].append(spread)
        for symbol, volume in _snapshot_numeric_map(snapshot.get("volumes", {})).items():
            per_symbol_series[symbol]["volumes"].append(volume)
        for symbol, depth in _snapshot_numeric_map(snapshot.get("depths", {})).items():
            per_symbol_series[symbol]["depths"].append(depth)

    per_symbol: Dict[str, Dict[str, Any]] = {}
    all_spreads: list[float] = []
    all_volumes: list[float] = []
    all_depths: list[float] = []
    volatilities: list[float] = []

    for symbol, series in per_symbol_series.items():
        spreads = series["spreads"]
        volumes = series["volumes"]
        depths = series["depths"]
        prices = series["prices"]
        symbol_volatility = _return_volatility(prices)
        if symbol_volatility > 0:
            volatilities.append(symbol_volatility)
        all_spreads.extend(spreads)
        all_volumes.extend(volumes)
        all_depths.extend(depths)
        per_symbol[symbol] = {
            "avg_spread": _mean_or_zero(spreads),
            "avg_volume": _mean_or_zero(volumes),
            "price_volatility": symbol_volatility,
            "avg_depth": _mean_or_zero(depths),
            "liquidity_change": _relative_segment_change(volumes),
            "depth_change": _relative_segment_change(depths),
        }

    return {
        "avg_spread": _mean_or_zero(all_spreads),
        "avg_volume": _mean_or_zero(all_volumes),
        "price_volatility": round(mean(volatilities), 4) if volatilities else 0.0,
        "avg_depth": _mean_or_zero(all_depths),
        "liquidity_change": _relative_segment_change(all_volumes),
        "depth_change": _relative_segment_change(all_depths),
        "per_symbol": per_symbol,
    }


def _build_risk_control_metrics(
    *,
    config: ExperimentConfig,
    order_intents: Sequence[Mapping[str, Any]],
    risk_events: Sequence[Mapping[str, Any]],
    returns_metrics: Mapping[str, Any],
    risk_metrics: Mapping[str, Any],
) -> Dict[str, Any]:
    if not config.enable_risk:
        return {
            "enabled": False,
            "status": "disabled",
            "check_count": 0,
            "reject_count": 0,
            "reject_reasons": {},
            "top_rejected_agent": None,
            "return_comparison": {
                "available": False,
                "current_total_return": returns_metrics["report"]["total_return"],
            },
            "drawdown_comparison": {
                "available": False,
                "current_max_drawdown": risk_metrics["max_drawdown"],
            },
        }

    reason_counts = Counter(_normalize_reject_reason(payload.get("reason")) for payload in risk_events)
    rejected_agents = Counter(str(payload.get("agent_id") or "") for payload in risk_events)

    return {
        "enabled": True,
        "status": "enabled",
        "check_count": len(order_intents),
        "reject_count": len(risk_events),
        "reject_reasons": dict(reason_counts),
        "top_rejected_agent": rejected_agents.most_common(1)[0][0] if rejected_agents else None,
        "return_comparison": {
            "available": False,
            "current_total_return": returns_metrics["report"]["total_return"],
        },
        "drawdown_comparison": {
            "available": False,
            "current_max_drawdown": risk_metrics["max_drawdown"],
        },
    }


def _build_advisor_metrics(
    *,
    enabled: bool,
    advisor_history: Sequence[Mapping[str, Any]],
    snapshots: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not enabled:
        return {
            "enabled": False,
            "status": "disabled",
            "suggestion_count": 0,
            "buy_suggestions": 0,
            "sell_suggestions": 0,
            "hold_suggestions": 0,
            "avg_confidence": None,
            "avg_forward_return": None,
            "hit_rate": None,
            "high_confidence_suggestion_count": 0,
            "high_confidence_forward_return": None,
            "suggestion_window_steps": ADVISOR_FORWARD_WINDOW,
        }

    price_lookup = _build_price_lookup(snapshots)
    confidences = [
        float(card.get("confidence", 0.0) or 0.0)
        for card in advisor_history
        if card.get("confidence") is not None
    ]
    buy_count = 0
    sell_count = 0
    hold_count = 0
    adjusted_returns: list[float] = []
    hits = 0
    evaluated = 0
    high_confidence_returns: list[float] = []

    for card in advisor_history:
        action = str(card.get("action") or "")
        if action in BUY_ADVISOR_ACTIONS:
            buy_count += 1
        elif action in SELL_ADVISOR_ACTIONS:
            sell_count += 1
        elif action in HOLD_ADVISOR_ACTIONS:
            hold_count += 1

        evaluation = _evaluate_advisor_card(card, price_lookup)
        if evaluation is None:
            continue
        evaluated += 1
        adjusted_returns.append(evaluation["adjusted_return"])
        if evaluation["hit"]:
            hits += 1
        confidence = float(card.get("confidence", 0.0) or 0.0)
        if confidence >= HIGH_CONFIDENCE_THRESHOLD:
            high_confidence_returns.append(evaluation["adjusted_return"])

    return {
        "enabled": True,
        "status": "enabled",
        "suggestion_count": len(advisor_history),
        "buy_suggestions": buy_count,
        "sell_suggestions": sell_count,
        "hold_suggestions": hold_count,
        "avg_confidence": round(mean(confidences), 4) if confidences else None,
        "avg_forward_return": round(mean(adjusted_returns), 4) if adjusted_returns else None,
        "hit_rate": round(hits / evaluated, 4) if evaluated > 0 else None,
        "high_confidence_suggestion_count": len(
            [confidence for confidence in confidences if confidence >= HIGH_CONFIDENCE_THRESHOLD]
        ),
        "high_confidence_forward_return": (
            round(mean(high_confidence_returns), 4) if high_confidence_returns else None
        ),
        "suggestion_window_steps": ADVISOR_FORWARD_WINDOW,
    }


def _build_initial_positions(
    config: ExperimentConfig,
    agent_ids: Sequence[str],
) -> Dict[str, Dict[str, int]]:
    initial_positions = {agent_id: {} for agent_id in agent_ids}
    for spec in config.agents:
        if not spec.enabled or spec.agent_id not in initial_positions:
            continue
        quantity = int(spec.params.get("initial_position_per_symbol", 0) or 0)
        if quantity <= 0:
            continue
        initial_positions[spec.agent_id] = {symbol: quantity for symbol in config.symbols}
    return initial_positions


def _build_agent_value_series(
    agent_id: str,
    snapshots: Sequence[Mapping[str, Any]],
    initial_value: float,
) -> list[float]:
    series = [float(initial_value or 0.0)]
    current_value = float(initial_value or 0.0)
    for snapshot in snapshots:
        agent_values = snapshot.get("agent_values", {}) or {}
        if agent_id in agent_values:
            current_value = float(agent_values.get(agent_id, current_value) or current_value)
        series.append(current_value)
    return series


def _estimate_trade_losses_by_agent(
    trade_events: Sequence[Mapping[str, Any]],
    last_prices: Mapping[str, float],
) -> Dict[str, list[float]]:
    losses: Dict[str, list[float]] = defaultdict(list)
    for payload in trade_events:
        symbol = str(payload.get("symbol") or "")
        quantity = int(payload.get("quantity", 0) or 0)
        trade_price = float(payload.get("price", 0.0) or 0.0)
        final_price = float(last_prices.get(symbol, trade_price) or trade_price)
        buyer_pnl = (final_price - trade_price) * quantity
        seller_pnl = (trade_price - final_price) * quantity
        losses[str(payload.get("buyer_id") or "")].append(min(0.0, buyer_pnl))
        losses[str(payload.get("seller_id") or "")].append(min(0.0, seller_pnl))
    return losses


def _estimate_holding_periods(
    trade_events: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[str, float] | Dict[str, int]]:
    lots_by_agent_symbol: Dict[str, Dict[str, Deque[tuple[int, float]]]] = defaultdict(
        lambda: defaultdict(deque)
    )
    per_agent_duration_sum: Dict[str, float] = defaultdict(float)
    per_agent_closed_quantity: Dict[str, int] = defaultdict(int)

    events = sorted(
        (
            {
                "symbol": str(payload.get("symbol") or ""),
                "timestamp": float(payload.get("timestamp", 0.0) or 0.0),
                "quantity": int(payload.get("quantity", 0) or 0),
                "buyer_id": str(payload.get("buyer_id") or ""),
                "seller_id": str(payload.get("seller_id") or ""),
            }
            for payload in trade_events
        ),
        key=lambda item: item["timestamp"],
    )

    for event in events:
        quantity = event["quantity"]
        if quantity <= 0:
            continue

        buyer_lots = lots_by_agent_symbol[event["buyer_id"]][event["symbol"]]
        buyer_lots.append((quantity, event["timestamp"]))

        seller_lots = lots_by_agent_symbol[event["seller_id"]][event["symbol"]]
        remaining = quantity
        while remaining > 0 and seller_lots:
            lot_qty, buy_timestamp = seller_lots[0]
            matched = min(remaining, lot_qty)
            remaining -= matched
            lot_qty -= matched
            per_agent_duration_sum[event["seller_id"]] += max(0.0, event["timestamp"] - buy_timestamp) * matched
            per_agent_closed_quantity[event["seller_id"]] += matched
            if lot_qty == 0:
                seller_lots.popleft()
            else:
                seller_lots[0] = (lot_qty, buy_timestamp)

    return {
        "per_agent_duration_sum": per_agent_duration_sum,
        "per_agent_closed_quantity": per_agent_closed_quantity,
    }


def _build_price_lookup(
    snapshots: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[int, float]]:
    lookup: Dict[str, Dict[int, float]] = defaultdict(dict)
    for snapshot in snapshots:
        step = int(snapshot.get("step", 0) or 0)
        if step <= 0:
            continue
        for symbol, price in _snapshot_numeric_map(snapshot.get("prices", {})).items():
            lookup[symbol][step] = price
    return lookup


def _evaluate_advisor_card(
    card: Mapping[str, Any],
    price_lookup: Mapping[str, Mapping[int, float]],
) -> Dict[str, Any] | None:
    symbol = str(card.get("symbol") or "")
    step = int(card.get("updated_step", 0) or 0)
    if not symbol or step <= 0:
        return None

    series = price_lookup.get(symbol, {})
    if not series:
        return None
    current_price = _safe_float(card.get("current_price"))
    if current_price is None:
        current_price = _safe_float(series.get(step))
    if current_price in (None, 0):
        return None

    future_price = None
    for candidate_step in range(step + ADVISOR_FORWARD_WINDOW, step, -1):
        future_price = _safe_float(series.get(candidate_step))
        if future_price is not None:
            break
    if future_price is None:
        return None

    future_return = (future_price - current_price) / current_price
    action = str(card.get("action") or "")
    if action in BUY_ADVISOR_ACTIONS:
        adjusted_return = future_return
        hit = future_return > 0
    elif action in SELL_ADVISOR_ACTIONS:
        adjusted_return = -future_return
        hit = future_return < 0
    else:
        adjusted_return = -abs(future_return)
        hit = abs(future_return) <= 0.01

    return {
        "adjusted_return": round(adjusted_return, 4),
        "hit": hit,
    }


def _snapshot_numeric_map(raw: Mapping[str, Any]) -> Dict[str, float]:
    return {
        str(key): float(value)
        for key, value in (raw or {}).items()
        if _safe_float(value) is not None
    }


def _position_value(positions: Mapping[str, int], prices: Mapping[str, float]) -> float:
    total = 0.0
    for symbol, quantity in (positions or {}).items():
        price = _safe_float(prices.get(symbol))
        if price is None:
            continue
        total += abs(int(quantity or 0)) * price
    return round(total, 4)


def _position_concentration(
    positions: Mapping[str, int],
    prices: Mapping[str, float],
    portfolio_value: float,
) -> float:
    if portfolio_value <= 0:
        return 0.0
    exposures = []
    for symbol, quantity in (positions or {}).items():
        price = _safe_float(prices.get(symbol))
        if price is None:
            continue
        exposures.append(abs(int(quantity or 0)) * price)
    if not exposures:
        return 0.0
    return round(max(exposures) / portfolio_value, 4)


def _returns(series: Sequence[float]) -> list[float]:
    values = [float(value) for value in series if value is not None]
    out: list[float] = []
    for previous, current in zip(values, values[1:]):
        if previous == 0:
            continue
        out.append((current - previous) / previous)
    return out


def _max_drawdown(series: Sequence[float]) -> float:
    if not series:
        return 0.0
    peak = float(series[0])
    max_drawdown = 0.0
    for value in series:
        numeric_value = float(value)
        if numeric_value > peak:
            peak = numeric_value
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - numeric_value) / peak)
    return round(max_drawdown, 4)


def _return_volatility(series: Sequence[float]) -> float:
    returns = _returns(series)
    if len(returns) < 2:
        return 0.0
    return round(pstdev(returns), 4)


def _simple_sharpe(series: Sequence[float]) -> float:
    returns = _returns(series)
    if not returns:
        return 0.0
    volatility = pstdev(returns) if len(returns) > 1 else 0.0
    if volatility == 0:
        return 0.0
    return round(mean(returns) / volatility, 4)


def _max_loss(losses: Iterable[float]) -> float:
    numeric_losses = [abs(float(loss)) for loss in losses if float(loss) < 0]
    return round(max(numeric_losses), 4) if numeric_losses else 0.0


def _relative_segment_change(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    midpoint = max(1, len(values) // 2)
    first_segment = list(values[:midpoint])
    second_segment = list(values[midpoint:])
    first_mean = mean(first_segment) if first_segment else 0.0
    second_mean = mean(second_segment) if second_segment else 0.0
    if first_mean == 0:
        return 0.0 if second_mean == 0 else 1.0
    return round((second_mean - first_mean) / first_mean, 4)


def _mean_or_zero(values: Sequence[float]) -> float:
    return round(mean(values), 4) if values else 0.0


def _normalize_reject_reason(reason: Any) -> str:
    text = str(reason or "").strip()
    if not text:
        return "unknown"
    if ":" in text:
        return text.split(":", 1)[0].strip()
    return text


def _blank_trading_agent_stats() -> Dict[str, Any]:
    return {
        "orders": 0,
        "accepted_orders": 0,
        "filled_orders": 0,
        "unfilled_orders": 0,
        "resting_orders": 0,
        "rejected_orders": 0,
        "buy_orders": 0,
        "sell_orders": 0,
        "hold_decisions": 0,
        "trade_count": 0,
        "turnover": 0.0,
        "avg_holding_period": 0.0,
    }


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
