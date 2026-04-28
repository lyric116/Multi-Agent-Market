from __future__ import annotations

import uuid
from collections import defaultdict, deque
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from ...config import CONFIG
from ...environment.event_hub import (EV_ORDER_ACK, EV_ORDER_APPROVED,
                                      EV_ORDER_CMD, EV_ORDER_EXECUTED,
                                      EV_ORDER_INTENT, EV_ORDER_REJECT,
                                      EV_TRADE, EventHub)
from ...utils.logger import setup_logger
from .order import Order, OrderSide, OrderStatus, OrderType, Trade
from .orderbook import OrderBook

logger = setup_logger(__name__)


class Exchange:
    def __init__(self, initial_cash: float = None, hub: Optional[EventHub] = None):
        if initial_cash is None:
            initial_cash = CONFIG.exchange.default_initial_cash

        self.initial_cash = initial_cash

        self.order_books: Dict[str, OrderBook] = {}
        self.cash_balances: Dict[str, float] = {}
        self.position_records: Dict[str, Dict[str, int]] = {}
        self.agent_profiles: Dict[str, Dict[str, Any]] = {}
        self.order_records: Dict[str, Order] = {}
        self.trade_records: List[Trade] = []

        # 性能优化：交易历史索引 / Performance optimization: trade history index
        self._trades_by_symbol: Dict[str, List[Trade]] = defaultdict(list)
        self._trades_by_agent: Dict[str, List[Trade]] = defaultdict(list)

        self.current_time = 0

        self.hub = hub or EventHub()
        self._order_sid = ""
        self._risk_policy: Optional[
            Callable[[Order, Dict[str, Any]], Optional[str]]
        ] = None

        self._seen: Set[str] = set()
        self._seen_q: Deque[str] = deque()
        self._seen_cap = CONFIG.exchange.seen_cache_size

    def set_hub(self, hub: EventHub) -> None:
        self.hub = hub

    def set_risk_policy(
        self, policy: Optional[Callable[[Order, Dict[str, Any]], Optional[str]]]
    ) -> None:
        self._risk_policy = policy

    def _has(self, key: str) -> bool:
        return bool(key) and key in self._seen

    def _mark(self, key: str) -> None:
        if not key or key in self._seen:
            return
        self._seen.add(key)
        self._seen_q.append(key)
        while len(self._seen_q) > self._seen_cap:
            old = self._seen_q.popleft()
            self._seen.discard(old)

    def start_order_consumer(self) -> None:
        if self._order_sid:
            return
        self._order_sid = self.hub.on(
            EV_ORDER_CMD, self._on_order_cmd, name="exchange_order_cmd"
        )

    def stop_order_consumer(self) -> None:
        if not self._order_sid:
            return
        self.hub.off(EV_ORDER_CMD, self._order_sid)
        self._order_sid = ""

    def _on_order_cmd(self, msg: Dict) -> None:
        """处理订单命令事件（修复逻辑）/ Handle order command event (fixed logic)"""
        payload = msg.get("payload") or {}
        cmd_id = str(msg.get("id") or payload.get("cmd_id") or "")
        if self._has(cmd_id):
            return

        try:
            order_type = OrderType(str(payload.get("order_type", "")).lower())
            side = OrderSide(str(payload.get("side", "")).lower())
            qty = int(payload.get("quantity"))
            raw = payload.get("price")
            px = None if raw is None else float(raw)
        except Exception as exc:
            logger.error(f"Order command failed: {exc}", exc_info=True)
            self._emit_order_reject(
                cmd_id=cmd_id or None,
                agent_id=str(payload.get("agent_id") or ""),
                symbol=str(payload.get("symbol") or ""),
                reason=str(exc),
                order_payload=None,
            )
            return

        try:
            self.submit_order(
                agent_id=str(payload.get("agent_id")),
                symbol=str(payload.get("symbol")),
                order_type=order_type,
                side=side,
                quantity=qty,
                price=px,
                cmd_id=cmd_id or None,
            )
            # ✅ 修复：只在成功后标记 / Fixed: only mark on success
            self._mark(cmd_id)

        except Exception as exc:
            logger.error(f"Order command failed: {exc}", exc_info=True)
            # ✅ 修复：失败时不标记，允许重试 / Fixed: don't mark on failure

    def publish_order_cmd(
        self,
        agent_id: str,
        symbol: str,
        order_type: OrderType,
        side: OrderSide,
        quantity: int,
        price: Optional[float] = None,
        cmd_id: Optional[str] = None,
    ) -> str:
        msg = self.hub.emit(
            EV_ORDER_CMD,
            {
                "cmd_id": cmd_id,
                "agent_id": agent_id,
                "symbol": symbol,
                "order_type": order_type.value,
                "side": side.value,
                "quantity": int(quantity),
                "price": None if price is None else float(price),
            },
            key=cmd_id or f"{agent_id}:{symbol}:{self.current_time}",
            src=f"agent:{agent_id}",
            eid=cmd_id,
        )
        return str(msg["id"])

    def register_agent(
        self,
        agent_id: str,
        initial_cash: Optional[float] = None,
        *,
        agent_type: Optional[str] = None,
    ) -> None:
        if agent_id in self.cash_balances:
            raise ValueError(f"Agent {agent_id} already registered")

        cash = initial_cash if initial_cash is not None else self.initial_cash
        self.cash_balances[agent_id] = cash
        self.position_records[agent_id] = {}
        self.agent_profiles[agent_id] = {
            "agent_type": agent_type or "unknown",
        }

    def get_agent_profile(self, agent_id: str) -> Dict[str, Any]:
        return dict(self.agent_profiles.get(agent_id, {}))

    def get_agent_type(self, agent_id: str) -> str | None:
        profile = self.agent_profiles.get(agent_id) or {}
        raw = profile.get("agent_type")
        if raw in (None, ""):
            return None
        return str(raw)

    def add_symbol(self, symbol: str) -> None:
        if symbol not in self.order_books:
            self.order_books[symbol] = OrderBook(symbol)

    def submit_order(
        self,
        agent_id: str,
        symbol: str,
        order_type: OrderType,
        side: OrderSide,
        quantity: int,
        price: Optional[float] = None,
        cmd_id: Optional[str] = None,
    ) -> Tuple[Order, List[Trade]]:
        if agent_id not in self.cash_balances:
            raise ValueError(f"Agent {agent_id} not registered")

        if symbol not in self.order_books:
            raise ValueError(f"Symbol {symbol} not found")

        order = Order(
            order_id=str(uuid.uuid4()),
            agent_id=agent_id,
            symbol=symbol,
            order_type=order_type,
            side=side,
            quantity=quantity,
            price=price,
            timestamp=self.current_time,
        )
        order_payload = order.to_dict()
        order_payload["cmd_id"] = cmd_id

        self.hub.emit(
            EV_ORDER_INTENT,
            order_payload,
            key=cmd_id or order.order_id,
            src=f"agent:{agent_id}",
        )

        pre_trade_error = self._run_pre_trade_risk_checks(order, order_payload)
        if pre_trade_error is not None:
            self._emit_order_reject(
                cmd_id=cmd_id,
                agent_id=agent_id,
                symbol=symbol,
                reason=pre_trade_error,
                order_payload=order_payload,
            )
            raise ValueError(pre_trade_error)

        risk_error = self._risk_check(order)
        if risk_error is not None:
            self._emit_order_reject(
                cmd_id=cmd_id,
                agent_id=agent_id,
                symbol=symbol,
                reason=risk_error,
                order_payload=order_payload,
            )
            raise ValueError(risk_error)

        self.hub.emit(
            EV_ORDER_APPROVED,
            order_payload,
            key=cmd_id or order.order_id,
            src="risk",
        )

        self.order_records[order.order_id] = order
        trades = self.order_books[symbol].add_order(order)

        for trade in trades:
            trade.timestamp = float(self.current_time)
            self._settle_trade(trade)
            trade_payload = trade.to_dict()
            trade_payload.update(
                {
                    "side": order.side.value,
                    "cmd_id": cmd_id,
                    "order_id": order.order_id,
                }
            )
            self.hub.emit(
                EV_TRADE,
                trade_payload,
                key=trade.trade_id,
                src="exchange",
            )

        self.trade_records.extend(trades)
        order_payload = order.to_dict()
        order_payload.update(
            {
                "cmd_id": cmd_id,
                "trade_ids": [t.trade_id for t in trades],
            }
        )

        self.hub.emit(
            EV_ORDER_ACK,
            order_payload,
            key=cmd_id or order.order_id,
            src="exchange",
        )
        self.hub.emit(
            EV_ORDER_EXECUTED,
            order_payload,
            key=cmd_id or order.order_id,
            src="exchange",
        )

        if cmd_id:
            self._mark(cmd_id)

        return order, trades

    def _run_pre_trade_risk_checks(
        self, order: Order, payload: Dict[str, Any]
    ) -> Optional[str]:
        if self._risk_policy is None:
            return None
        return self._risk_policy(order, payload)

    def _emit_order_reject(
        self,
        *,
        cmd_id: Optional[str],
        agent_id: str,
        symbol: str,
        reason: str,
        order_payload: Optional[Dict[str, Any]],
    ) -> None:
        payload: Dict[str, Any] = {
            "cmd_id": cmd_id,
            "agent_id": agent_id,
            "symbol": symbol,
            "reason": reason,
        }
        if order_payload:
            payload.update(order_payload)
            payload["reason"] = reason
        self.hub.emit(
            EV_ORDER_REJECT,
            payload,
            key=cmd_id or payload.get("order_id") or agent_id,
            src="risk",
        )

    def _risk_check(self, order: Order) -> Optional[str]:
        """风险检查，返回明确拒绝原因；通过时返回 None。"""
        aid = order.agent_id

        if order.is_buy:
            required = self._estimate_buy_cost(order)
            if required is None:
                return (
                    "Insufficient liquidity: cannot estimate market buy cost "
                    f"for {order.symbol}"
                )
            available_cash = self.cash_balances[aid]
            if available_cash < required:
                return (
                    f"Insufficient cash: available={available_cash:.2f}, "
                    f"required={required:.2f}"
                )
            return None

        pos = self.position_records[aid].get(order.symbol, 0)
        if pos < order.quantity:
            return (
                f"Insufficient position: available={pos}, "
                f"required={order.quantity}"
            )
        return None

    def _estimate_buy_cost(self, order: Order) -> Optional[float]:
        if order.order_type == OrderType.LIMIT:
            if order.price is None:
                return None
            return order.price * order.quantity

        book = self.order_books[order.symbol]
        return book.estimate_cost(OrderSide.BUY, order.quantity)

    def _settle_trade(self, trade: Trade) -> None:
        """结算交易（添加索引）/ Settle trade with index update"""
        buyer = trade.buyer_id
        seller = trade.seller_id
        symbol = trade.symbol
        qty = trade.quantity
        gross = trade.price * qty

        self.cash_balances[buyer] -= gross
        self.cash_balances[seller] += gross

        if symbol not in self.position_records[buyer]:
            self.position_records[buyer][symbol] = 0
        if symbol not in self.position_records[seller]:
            self.position_records[seller][symbol] = 0

        self.position_records[buyer][symbol] += qty
        self.position_records[seller][symbol] -= qty

        # ✅ 性能优化：更新索引 / Performance optimization: update index
        self._trades_by_symbol[symbol].append(trade)
        self._trades_by_agent[buyer].append(trade)
        self._trades_by_agent[seller].append(trade)

    def cancel_order(self, order_id: str) -> bool:
        if order_id not in self.order_records:
            return False
        order = self.order_records[order_id]
        return self.order_books[order.symbol].cancel_order(order_id)

    def get_order_book(self, symbol: str) -> Optional[OrderBook]:
        return self.order_books.get(symbol)

    def get_order(self, order_id: str) -> Optional[Order]:
        return self.order_records.get(order_id)

    def list_orders(
        self,
        agent_id: Optional[str] = None,
        symbol: Optional[str] = None,
        active_only: bool = False,
    ) -> List[Order]:
        orders = list(self.order_records.values())

        if agent_id is not None:
            orders = [order for order in orders if order.agent_id == agent_id]
        if symbol is not None:
            orders = [order for order in orders if order.symbol == symbol]
        if active_only:
            orders = [
                order
                for order in orders
                if order.status not in (OrderStatus.FILLED, OrderStatus.CANCELLED)
            ]

        return orders

    def get_account(self, agent_id: str) -> Dict:
        if agent_id not in self.cash_balances:
            raise ValueError(f"Agent {agent_id} not found")

        return {
            "cash": self.cash_balances[agent_id],
            "positions": self.position_records[agent_id].copy(),
            "portfolio_value": self._calc_portfolio_value(agent_id),
        }

    def _calc_portfolio_value(self, agent_id: str) -> float:
        """计算投资组合价值 / Calculate portfolio value"""
        total = self.cash_balances[agent_id]

        for symbol, qty in self.position_records[agent_id].items():
            if qty == 0:
                continue
            book = self.order_books[symbol]
            mid = book.mid_price
            if mid is None:
                mid = book.last_price
            if mid is not None:
                total += qty * mid

        return total

    def get_market_data(self, symbol: str) -> Dict:
        if symbol not in self.order_books:
            raise ValueError(f"Symbol {symbol} not found")

        book = self.order_books[symbol]
        bids, asks = book.get_depth(levels=5)

        return {
            "symbol": symbol,
            "best_bid": book.best_bid,
            "best_ask": book.best_ask,
            "mid_price": book.mid_price,
            "spread": book.spread,
            "last_price": book.last_price,
            "bids": bids,
            "asks": asks,
            "timestamp": self.current_time,
        }

    def step(self) -> None:
        self.current_time += 1

    def update_price(self, symbol: str, price: float) -> None:
        """更新市场价格（简化名称）/ Update market price (simplified name)"""
        if symbol not in self.order_books:
            raise ValueError(f"Symbol {symbol} not found")
        self.order_books[symbol].last_price = float(price)

    def get_trade_history(
        self,
        symbol: Optional[str] = None,
        agent_id: Optional[str] = None,
        agentId: Optional[str] = None,
    ) -> List[Trade]:
        """获取交易历史（使用索引优化）/ Get trade history with index optimization"""
        if agent_id is None:
            agent_id = agentId

        # ✅ 性能优化：优先使用索引 / Performance optimization: use index when possible
        if symbol is not None and agent_id is None:
            return self._trades_by_symbol.get(symbol, []).copy()

        if agent_id is not None and symbol is None:
            return self._trades_by_agent.get(agent_id, []).copy()

        # 需要同时过滤时，使用较小的集合作为基础
        if symbol is not None and agent_id is not None:
            agent_trades = self._trades_by_agent.get(agent_id, [])
            return [t for t in agent_trades if t.symbol == symbol]

        # 都不指定时返回全部
        return self.trade_records.copy()

    def __repr__(self) -> str:
        return (
            f"Exchange(symbols={list(self.order_books.keys())}, "
            f"agents={len(self.cash_balances)}, trades={len(self.trade_records)})"
        )
