from __future__ import annotations

import unittest

from tests._dependency_stubs import install

install()

from src.agents.ReActAgents import StrategyAgent


class RecordingExchange:
    def __init__(self):
        self.calls = []

    def submit_order(self, **kwargs):
        self.calls.append(kwargs)
        raise AssertionError("advice mode should not submit orders")


def build_agent(exchange: RecordingExchange) -> StrategyAgent:
    agent = StrategyAgent.__new__(StrategyAgent)
    agent.agent_id = "strategy-1"
    agent.exchange = exchange
    agent.symbols = ["AAPL"]
    agent.memory_store = None
    agent.memory = []
    agent.step_count = 1
    agent.allow_live_trading = False
    return agent


class Step6StrategyAdviceModeTests(unittest.TestCase):
    def test_advice_mode_records_trace_without_submitting(self) -> None:
        exchange = RecordingExchange()
        agent = build_agent(exchange)

        agent.act("建议：买入，理由：趋势向上但当前仅建议模式。")

        self.assertEqual(exchange.calls, [])
        self.assertEqual(agent.get_last_trace()["final_action"], "advice_only")
        self.assertEqual(agent.memory[-1]["meta"]["action"], "advice_only")

    def test_advice_mode_keeps_llm_errors_as_decision_errors(self) -> None:
        exchange = RecordingExchange()
        agent = build_agent(exchange)

        agent.act("LLM error: upstream overloaded")

        self.assertEqual(exchange.calls, [])
        self.assertEqual(agent.get_last_trace()["final_action"], "decision_error")
        self.assertEqual(agent.get_last_trace()["errors"], ["llm_error"])


if __name__ == "__main__":
    unittest.main()
