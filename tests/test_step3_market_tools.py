from __future__ import annotations

import unittest

from tests._dependency_stubs import install

install()

from src.agents.BaseAgent import BaseAgent
from src.agents.tool.create_tools import create_all_tools
from src.agents.tool.marketTools import (
    GetAccountTool,
    GetOrderStatusTool,
    GetTradeHistoryTool,
    SubmitOrderTool,
)
from src.environment.event_hub import EventHub
from src.market.models.exchange import Exchange
from src.market.models.order import OrderSide, OrderType


class LoggingAgent(BaseAgent):
    def step(self) -> None:
        return None


class DummyNewsGenerator:
    def get_recent_news(self, n: int):
        return []


class Step3MarketToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hub = EventHub()
        self.exchange = Exchange(initial_cash=10_000.0, hub=self.hub)
        self.exchange.add_symbol("AAPL")
        self.exchange.register_agent("buyer")
        self.exchange.register_agent("seller")
        self.exchange.position_records["seller"]["AAPL"] = 10

    def test_unmatched_limit_order_returns_remaining_quantity(self) -> None:
        tool = SubmitOrderTool(exchange=self.exchange, agent_id="buyer")

        result = tool._run(
            symbol="AAPL",
            side="buy",
            quantity=2,
            order_type="limit",
            price=90.0,
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["remaining_quantity"], 2)
        self.assertEqual(result["status"], "pending")
        self.assertEqual(result["num_trades"], 0)

    def test_immediate_fill_returns_trade_context(self) -> None:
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
        self.assertEqual(result["filled_quantity"], 2)
        self.assertEqual(result["remaining_quantity"], 0)
        self.assertEqual(result["num_trades"], 1)
        self.assertEqual(result["trades"][0]["buyer_id"], "buyer")
        self.assertEqual(result["trades"][0]["seller_id"], "seller")
        self.assertEqual(result["trades"][0]["quantity"], 2)

        history_tool = GetTradeHistoryTool(exchange=self.exchange, agent_id="buyer")
        history = history_tool._run(symbol="AAPL", limit=10)
        self.assertTrue(history["success"])
        self.assertEqual(history["num_trades"], 1)
        self.assertEqual(history["trades"][0]["counterparty_id"], "seller")

    def test_insufficient_cash_returns_reject_reason(self) -> None:
        low_cash_exchange = Exchange(initial_cash=50.0, hub=EventHub())
        low_cash_exchange.add_symbol("AAPL")
        low_cash_exchange.register_agent("buyer")
        low_cash_exchange.register_agent("seller")
        low_cash_exchange.position_records["seller"]["AAPL"] = 10
        tool = SubmitOrderTool(exchange=low_cash_exchange, agent_id="buyer")

        before = low_cash_exchange.get_account("buyer")
        result = tool._run(
            symbol="AAPL",
            side="buy",
            quantity=1,
            order_type="limit",
            price=100.0,
        )
        after = low_cash_exchange.get_account("buyer")

        self.assertFalse(result["success"])
        self.assertIn("Insufficient cash", result["reject_reason"])
        self.assertEqual(before, after)

    def test_insufficient_position_returns_reject_reason(self) -> None:
        self.exchange.position_records["seller"]["AAPL"] = 0
        tool = SubmitOrderTool(exchange=self.exchange, agent_id="seller")

        result = tool._run(
            symbol="AAPL",
            side="sell",
            quantity=2,
            order_type="limit",
            price=100.0,
        )

        self.assertFalse(result["success"])
        self.assertIn("Insufficient position", result["reject_reason"])
        status_tool = GetOrderStatusTool(exchange=self.exchange, agent_id="seller")
        order_lookup = status_tool._run(order_id="missing-order")
        self.assertFalse(order_lookup["success"])

    def test_tool_result_can_be_logged_by_agent(self) -> None:
        self.exchange.submit_order(
            agent_id="seller",
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            side=OrderSide.SELL,
            quantity=1,
            price=100.0,
        )
        submit_tool = SubmitOrderTool(exchange=self.exchange, agent_id="buyer")
        account_tool = GetAccountTool(exchange=self.exchange, agent_id="buyer")
        agent = LoggingAgent(
            agent_id="logger-agent",
            exchange=self.exchange,
            symbols=["AAPL"],
        )

        submit_result = submit_tool._run(
            symbol="AAPL",
            side="buy",
            quantity=1,
            order_type="limit",
            price=100.0,
        )
        account_result = account_tool._run()
        agent.log(
            "tool outputs",
            meta={
                "submit_result": submit_result,
                "account_result": account_result,
            },
        )

        self.assertEqual(agent.memory[-1]["meta"]["submit_result"]["order_id"], submit_result["order_id"])
        self.assertIn("account", agent.memory[-1]["meta"]["account_result"])

    def test_create_all_tools_skips_memory_tools_without_store(self) -> None:
        tools = create_all_tools(
            exchange=self.exchange,
            news_generator=DummyNewsGenerator(),
            memory_store=None,
            agent_id="buyer",
        )

        tool_names = [tool.name for tool in tools]
        self.assertNotIn("read_memory", tool_names)
        self.assertNotIn("write_memory", tool_names)
        self.assertIn("submit_order", tool_names)

    def test_invalid_side_is_rejected_defensively(self) -> None:
        tool = SubmitOrderTool(exchange=self.exchange, agent_id="buyer")

        result = tool._run(
            symbol="AAPL",
            side="hold",
            quantity=1,
            order_type="limit",
            price=100.0,
        )

        self.assertFalse(result["success"])
        self.assertIn("invalid side", result["error"])
        self.assertEqual(self.exchange.get_order_book("AAPL").get_depth(), ([], []))

    def test_invalid_order_type_is_rejected_defensively(self) -> None:
        tool = SubmitOrderTool(exchange=self.exchange, agent_id="buyer")

        result = tool._run(
            symbol="AAPL",
            side="buy",
            quantity=1,
            order_type="stop",
            price=100.0,
        )

        self.assertFalse(result["success"])
        self.assertIn("invalid order_type", result["error"])
        self.assertEqual(self.exchange.get_order_book("AAPL").get_depth(), ([], []))


if __name__ == "__main__":
    unittest.main()
