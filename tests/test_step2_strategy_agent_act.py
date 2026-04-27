from __future__ import annotations

import types
import unittest

from tests._dependency_stubs import install

install()

from src.agents.ReActAgents import StrategyAgent
from src.market.models.order import OrderSide, OrderType


class RecordingExchange:
    def __init__(self):
        self.calls = []
        self.error = None

    def submit_order(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        order = types.SimpleNamespace(order_id="order-1")
        return order, []


def build_agent(exchange: RecordingExchange) -> StrategyAgent:
    agent = StrategyAgent.__new__(StrategyAgent)
    agent.agent_id = "strategy-1"
    agent.exchange = exchange
    agent.symbols = ["AAPL"]
    agent.memory_store = None
    agent.memory = []
    agent.step_count = 1
    return agent


class Step2StrategyAgentActTests(unittest.TestCase):
    def test_buy_action_uses_enum(self) -> None:
        exchange = RecordingExchange()
        agent = build_agent(exchange)

        agent.act(
            '{"name":"submit_order","parameters":{"symbol":"AAPL","side":"buy","quantity":10,"order_type":"limit","price":150.0}}'
        )

        self.assertEqual(len(exchange.calls), 1)
        call = exchange.calls[0]
        self.assertEqual(call["side"], OrderSide.BUY)
        self.assertEqual(call["order_type"], OrderType.LIMIT)
        self.assertEqual(call["quantity"], 10)
        self.assertEqual(call["price"], 150.0)

    def test_sell_action_uses_enum(self) -> None:
        exchange = RecordingExchange()
        agent = build_agent(exchange)

        agent.act(
            '{"name":"submit_order","parameters":{"symbol":"AAPL","side":"sell","quantity":5,"order_type":"limit","price":149.5}}'
        )

        self.assertEqual(len(exchange.calls), 1)
        call = exchange.calls[0]
        self.assertEqual(call["side"], OrderSide.SELL)
        self.assertEqual(call["order_type"], OrderType.LIMIT)
        self.assertEqual(call["quantity"], 5)
        self.assertEqual(call["price"], 149.5)

    def test_hold_action_creates_no_order(self) -> None:
        exchange = RecordingExchange()
        agent = build_agent(exchange)

        agent.act("保持观望")

        self.assertEqual(exchange.calls, [])
        self.assertEqual(agent.memory[-1]["meta"]["action"], "hold")

    def test_plain_text_hold_is_treated_as_hold(self) -> None:
        exchange = RecordingExchange()
        agent = build_agent(exchange)

        agent.act("建议：观望，等待更清晰信号。")

        self.assertEqual(exchange.calls, [])
        self.assertEqual(agent.get_last_trace()["final_action"], "hold")
        self.assertEqual(agent.memory[-1]["meta"]["action"], "hold")

    def test_plain_text_buy_advice_downgrades_to_advice_only(self) -> None:
        exchange = RecordingExchange()
        agent = build_agent(exchange)

        agent.act("建议：买入，理由：趋势向上，但本次未给出具体下单参数。")

        self.assertEqual(exchange.calls, [])
        self.assertEqual(agent.get_last_trace()["final_action"], "advice_only")
        self.assertEqual(agent.memory[-1]["meta"]["action"], "advice_only")
        self.assertEqual(agent.get_last_trace()["parsed_action"]["side"], "buy")

    def test_invalid_action_is_logged_and_ignored(self) -> None:
        exchange = RecordingExchange()
        agent = build_agent(exchange)

        agent.act(
            '{"name":"submit_order","parameters":{"symbol":"AAPL","side":"jump","quantity":10,"order_type":"limit","price":150.0}}'
        )

        self.assertEqual(exchange.calls, [])
        self.assertIn("invalid_side:jump", agent.memory[-1]["meta"]["reason"])

    def test_non_positive_quantity_is_logged_and_ignored(self) -> None:
        exchange = RecordingExchange()
        agent = build_agent(exchange)

        agent.act(
            '{"name":"submit_order","parameters":{"symbol":"AAPL","side":"buy","quantity":0,"order_type":"limit","price":150.0}}'
        )

        self.assertEqual(exchange.calls, [])
        self.assertEqual(agent.memory[-1]["meta"]["reason"], "invalid_quantity:0")

    def test_non_positive_price_is_logged_and_ignored(self) -> None:
        exchange = RecordingExchange()
        agent = build_agent(exchange)

        agent.act(
            '{"name":"submit_order","parameters":{"symbol":"AAPL","side":"buy","quantity":10,"order_type":"limit","price":-1}}'
        )

        self.assertEqual(exchange.calls, [])
        self.assertEqual(agent.memory[-1]["meta"]["reason"], "invalid_price:-1.0")


if __name__ == "__main__":
    unittest.main()
