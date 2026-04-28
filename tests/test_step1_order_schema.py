from __future__ import annotations

import unittest

from tests._dependency_stubs import install

install()

from src.agents.tool.marketTools import SubmitOrderTool
from src.environment.event_hub import EV_ORDER_ACK, EV_TRADE, EventHub
from src.environment.simulation import Simulation
from src.market.models.exchange import Exchange
from src.market.models.order import Order, OrderSide, OrderType


class NoopAgent:
    def step(self) -> None:
        return None


class Step1OrderSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hub = EventHub()
        self.exchange = Exchange(initial_cash=10_000.0, hub=self.hub)
        self.exchange.add_symbol("AAPL")
        self.exchange.register_agent("buyer")
        self.exchange.register_agent("seller")
        self.exchange.position_records["seller"]["AAPL"] = 10

    def test_order_uses_snake_case_fields(self) -> None:
        buy_order = Order(
            order_id="buy-1",
            agent_id="buyer",
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            side=OrderSide.BUY,
            quantity=5,
            price=100.0,
        )
        sell_order = Order(
            order_id="sell-1",
            agent_id="seller",
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            side=OrderSide.SELL,
            quantity=3,
            price=101.0,
        )

        self.assertEqual(buy_order.remaining_quantity, 5)
        self.assertEqual(sell_order.remaining_quantity, 3)
        self.assertIn("order_id", buy_order.to_dict())
        self.assertIn("filled_quantity", buy_order.to_dict())
        self.assertNotIn("orderId", buy_order.to_dict())
        self.assertNotIn("filledQuantity", buy_order.to_dict())

    def test_exchange_event_payloads_are_snake_case(self) -> None:
        order_acks = []
        trades = []
        self.hub.on(EV_ORDER_ACK, lambda msg: order_acks.append(msg["payload"]))
        self.hub.on(EV_TRADE, lambda msg: trades.append(msg["payload"]))

        self.exchange.submit_order(
            agent_id="seller",
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            side=OrderSide.SELL,
            quantity=2,
            price=100.0,
        )
        self.exchange.submit_order(
            agent_id="buyer",
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            side=OrderSide.BUY,
            quantity=2,
            price=100.0,
        )

        self.assertGreaterEqual(len(order_acks), 2)
        self.assertEqual(len(trades), 1)

        ack_payload = order_acks[-1]
        trade_payload = trades[0]
        for payload in (ack_payload, trade_payload):
            payload_keys = set(payload.keys())
            self.assertFalse(any(key.endswith("Id") for key in payload_keys))
            self.assertFalse(any("Quantity" in key for key in payload_keys))

        self.assertIn("order_id", ack_payload)
        self.assertIn("filled_quantity", ack_payload)
        self.assertIn("remaining_quantity", ack_payload)
        self.assertIn("trade_id", trade_payload)
        self.assertIn("buyer_id", trade_payload)
        self.assertIn("seller_id", trade_payload)

    def test_submit_order_tool_returns_consistent_fields(self) -> None:
        self.exchange.submit_order(
            agent_id="seller",
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            side=OrderSide.SELL,
            quantity=3,
            price=100.0,
        )
        tool = SubmitOrderTool(exchange=self.exchange, agent_id="buyer")

        result = tool._run(
            symbol="AAPL",
            side="buy",
            quantity=2,
            order_type="limit",
            price=100.0,
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["agent_id"], "buyer")
        self.assertEqual(result["side"], "buy")
        self.assertEqual(result["order_type"], "limit")
        self.assertEqual(result["filled_quantity"], 2)
        self.assertEqual(result["remaining_quantity"], 0)
        self.assertEqual(result["num_trades"], 1)
        self.assertIn("buyer_id", result["trades"][0])
        self.assertNotIn("orderId", result)
        self.assertNotIn("filledQuantity", result)

    def test_simulation_supports_snake_case_api_and_legacy_alias(self) -> None:
        sim = Simulation(
            exchange=Exchange(initial_cash=5_000.0, hub=EventHub()),
            symbols=["AAPL"],
            initial_cash=5_000.0,
            hub=EventHub(),
        )
        try:
            agent = NoopAgent()
            registered_id = sim.register_agent(agent, agent_id="agent-1")
            sim.agent_pnl["agent-1"].append(5_000.0)

            perf_new = sim.get_agent_performance("agent-1")
            perf_old = sim.getAgentPerformance("agent-1")

            self.assertEqual(registered_id, "agent-1")
            self.assertEqual(perf_new["agent_id"], "agent-1")
            self.assertEqual(perf_new, perf_old)
            self.assertEqual(sim.exchange.get_agent_type("agent-1"), "NoopAgent")
            self.assertEqual(
                sim.exchange.get_trade_history(agentId="agent-1"),
                sim.exchange.get_trade_history(agent_id="agent-1"),
            )
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
