from __future__ import annotations

import unittest

from tests._dependency_stubs import install

install()

from src.agents.ReActAgents import RiskAgent
from src.environment.event_hub import (EV_ORDER_APPROVED, EV_ORDER_INTENT,
                                       EV_ORDER_REJECT, EventHub)
from src.market.models.exchange import Exchange
from src.market.models.order import OrderSide, OrderType


class Step5RiskGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hub = EventHub()
        self.exchange = Exchange(initial_cash=10_000.0, hub=self.hub)
        self.exchange.add_symbol("AAPL")
        self.exchange.register_agent("buyer")
        self.exchange.register_agent("seller")
        self.exchange.position_records["seller"]["AAPL"] = 10
        self.exchange.update_price("AAPL", 100.0)
        self.risk_agent = RiskAgent(
            agent_id="risk-1",
            exchange=self.exchange,
            symbols=["AAPL"],
            tools=[],
            hub=self.hub,
        )
        self.intents = []
        self.approved = []
        self.rejected = []
        self.hub.on(EV_ORDER_INTENT, lambda msg: self.intents.append(msg["payload"]))
        self.hub.on(EV_ORDER_APPROVED, lambda msg: self.approved.append(msg["payload"]))
        self.hub.on(EV_ORDER_REJECT, lambda msg: self.rejected.append(msg["payload"]))

    def test_insufficient_cash_is_rejected_before_orderbook(self) -> None:
        low_cash_exchange = Exchange(initial_cash=50.0, hub=EventHub())
        low_cash_exchange.add_symbol("AAPL")
        low_cash_exchange.register_agent("buyer")
        low_cash_exchange.register_agent("seller")
        low_cash_exchange.position_records["seller"]["AAPL"] = 10
        low_cash_exchange.update_price("AAPL", 100.0)
        rejected = []
        low_cash_exchange.hub.on(EV_ORDER_REJECT, lambda msg: rejected.append(msg["payload"]))
        RiskAgent(
            agent_id="risk-1",
            exchange=low_cash_exchange,
            symbols=["AAPL"],
            tools=[],
            hub=low_cash_exchange.hub,
        )

        before = low_cash_exchange.get_account("buyer")
        with self.assertRaises(ValueError):
            low_cash_exchange.submit_order(
                agent_id="buyer",
                symbol="AAPL",
                order_type=OrderType.LIMIT,
                side=OrderSide.BUY,
                quantity=1,
                price=100.0,
            )
        after = low_cash_exchange.get_account("buyer")

        self.assertEqual(before, after)
        self.assertTrue(rejected[-1]["reason"].startswith("现金不足"))
        self.assertEqual(low_cash_exchange.get_order_book("AAPL").get_depth(), ([], []))

    def test_insufficient_position_is_rejected(self) -> None:
        self.exchange.position_records["seller"]["AAPL"] = 0

        with self.assertRaises(ValueError):
            self.exchange.submit_order(
                agent_id="seller",
                symbol="AAPL",
                order_type=OrderType.LIMIT,
                side=OrderSide.SELL,
                quantity=2,
                price=100.0,
            )

        self.assertTrue(self.rejected[-1]["reason"].startswith("持仓不足"))

    def test_oversized_quantity_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.exchange.submit_order(
                agent_id="buyer",
                symbol="AAPL",
                order_type=OrderType.LIMIT,
                side=OrderSide.BUY,
                quantity=101,
                price=100.0,
            )

        self.assertIn("数量超限", self.rejected[-1]["reason"])

    def test_large_price_deviation_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.exchange.submit_order(
                agent_id="buyer",
                symbol="AAPL",
                order_type=OrderType.LIMIT,
                side=OrderSide.BUY,
                quantity=1,
                price=150.0,
            )

        self.assertIn("价格偏离过大", self.rejected[-1]["reason"])

    def test_normal_order_is_approved_and_enters_exchange(self) -> None:
        order, trades = self.exchange.submit_order(
            agent_id="buyer",
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            side=OrderSide.BUY,
            quantity=2,
            price=100.0,
        )

        self.assertEqual(trades, [])
        self.assertEqual(len(self.intents), 1)
        self.assertEqual(len(self.approved), 1)
        self.assertEqual(order.order_id, self.approved[-1]["order_id"])
        self.assertIn(order.order_id, self.exchange.order_records)

    def test_high_frequency_orders_are_rejected(self) -> None:
        for price in (100.0, 99.5, 99.0, 98.5, 98.0):
            self.exchange.submit_order(
                agent_id="buyer",
                symbol="AAPL",
                order_type=OrderType.LIMIT,
                side=OrderSide.BUY,
                quantity=1,
                price=price,
            )

        with self.assertRaises(ValueError):
            self.exchange.submit_order(
                agent_id="buyer",
                symbol="AAPL",
                order_type=OrderType.LIMIT,
                side=OrderSide.BUY,
                quantity=1,
                price=97.5,
            )

        self.assertIn("下单频率超限", self.rejected[-1]["reason"])

    def test_order_frequency_limit_is_graded_by_agent_type(self) -> None:
        mm_exchange = Exchange(initial_cash=10_000.0, hub=EventHub())
        mm_exchange.add_symbol("AAPL")
        mm_exchange.register_agent("mm-1", agent_type="MarketMakerAgent")
        mm_exchange.register_agent("mom-1", agent_type="MomentumAgent")
        mm_exchange.update_price("AAPL", 100.0)
        mm_risk = RiskAgent(
            agent_id="risk-mm",
            exchange=mm_exchange,
            symbols=["AAPL"],
            tools=[],
            hub=mm_exchange.hub,
        )
        rejected = []
        mm_exchange.hub.on(EV_ORDER_REJECT, lambda msg: rejected.append(msg["payload"]))

        buyer_limit = self.risk_agent.resolve_order_frequency_limit("buyer")
        mm_limit = mm_risk.resolve_order_frequency_limit("mm-1")
        momentum_limit = mm_risk.resolve_order_frequency_limit("mom-1")

        self.assertEqual(buyer_limit["max_orders"], 5)
        self.assertEqual(mm_limit["max_orders"], 12)
        self.assertEqual(momentum_limit["max_orders"], 6)

        for index in range(12):
            mm_exchange.submit_order(
                agent_id="mm-1",
                symbol="AAPL",
                order_type=OrderType.LIMIT,
                side=OrderSide.BUY,
                quantity=1,
                price=100.0 - index * 0.1,
            )

        with self.assertRaises(ValueError):
            mm_exchange.submit_order(
                agent_id="mm-1",
                symbol="AAPL",
                order_type=OrderType.LIMIT,
                side=OrderSide.BUY,
                quantity=1,
                price=98.7,
            )

        for index in range(6):
            mm_exchange.submit_order(
                agent_id="mom-1",
                symbol="AAPL",
                order_type=OrderType.LIMIT,
                side=OrderSide.BUY,
                quantity=1,
                price=97.5 - index * 0.1,
            )

        with self.assertRaises(ValueError):
            mm_exchange.submit_order(
                agent_id="mom-1",
                symbol="AAPL",
                order_type=OrderType.LIMIT,
                side=OrderSide.BUY,
                quantity=1,
                price=96.8,
            )

        self.assertIn("下单频率超限", rejected[-1]["reason"])


if __name__ == "__main__":
    unittest.main()
