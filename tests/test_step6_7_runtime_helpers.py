from __future__ import annotations

import json
import unittest

from src.server.runtime_helpers import (
    LLMStartConfig,
    RuntimeStatusTracker,
    apply_trace_runtime_status,
    build_llm_status,
    build_runtime_status,
    build_tick_payload,
    extract_advisor_cards,
    extract_agent_traces,
    filter_live_trading_tools,
    format_runtime_status,
)


class FakeAgent:
    def __init__(self, agent_id: str, trace: dict):
        self.agent_id = agent_id
        self._trace = trace

    def get_last_trace(self):
        return self._trace


class FakeTool:
    def __init__(self, name: str):
        self.name = name


class FakeRequest:
    enable_llm_agents = True
    enable_news_agent = True
    enable_risk_agent = False
    enable_evaluator_agent = True
    enable_advisor_agent = True
    llm_allow_live_trading = False
    llm_max_tool_calls = 0


class RuntimeHelpersTests(unittest.TestCase):
    def test_start_config_from_request_and_tool_filtering(self) -> None:
        config = LLMStartConfig.from_request(FakeRequest())
        tools = [FakeTool("get_market_data"), FakeTool("submit_order")]

        filtered = filter_live_trading_tools(
            tools, allow_live_trading=config.llm_allow_live_trading
        )

        self.assertTrue(config.enable_llm_agents)
        self.assertTrue(config.enable_advisor_agent)
        self.assertEqual(config.llm_max_tool_calls, 1)
        self.assertEqual([tool.name for tool in filtered], ["get_market_data"])

    def test_extract_agent_traces_keeps_core_fields(self) -> None:
        agent = FakeAgent(
            "strategy-1",
            {
                "agent_id": "strategy-1",
                "provider": "openai_compatible",
                "model_name": "glm-4.7-flash",
                "initial_thought": "准备买入",
                "final_action": "submit_order",
                "final_response": "done",
                "errors": [],
                "tool_calls": [{"name": "submit_order"}],
                "tool_results": [{"success": True}],
                "observation": {"price": 100},
                "parsed_action": {"symbol": "AAPL"},
                "order_id": "order-1",
                "num_trades": 1,
            },
        )

        traces = extract_agent_traces([agent], current_step=12)

        self.assertEqual(len(traces), 1)
        self.assertEqual(traces[0]["tick"], 12)
        self.assertEqual(traces[0]["agent_id"], "strategy-1")
        self.assertEqual(traces[0]["agent_type"], "FakeAgent")
        self.assertEqual(traces[0]["final_action"], "submit_order")
        self.assertEqual(traces[0]["provider"], "openai_compatible")
        self.assertEqual(traces[0]["order_id"], "order-1")

    def test_extract_agent_traces_sanitizes_nested_recent_traces(self) -> None:
        nested_trace = {
            "tick": 3,
            "trace_step": 3,
            "agent_id": "advisor-older",
            "agent_type": "AdvisorAgent",
            "final_action": "advisor_cards_generated",
            "final_response": "AAPL:观望(42%)",
            "errors": [],
            "parsed_action": None,
            "observation": {
                "recent_traces": [
                    {
                        "tick": 2,
                        "trace_step": 2,
                        "agent_id": "strategy-1",
                        "agent_type": "StrategyAgent",
                        "final_action": "submit_order",
                        "final_response": "AAPL 买入",
                        "errors": [],
                        "parsed_action": {"symbol": "AAPL", "side": "buy"},
                        "trace": {"observation": {"recent_traces": [{"agent_id": "very-old"}]}},
                        "observation": {"recent_traces": [{"agent_id": "very-old"}]},
                    }
                ]
            },
        }
        agent = FakeAgent(
            "advisor-1",
            {
                "agent_id": "advisor-1",
                "final_action": "advisor_cards_generated",
                "final_response": "AAPL:观望(42%)",
                "observation": {
                    "recent_traces": [nested_trace],
                    "recent_news": [{"symbol": "AAPL", "news": "x"}],
                },
            },
        )

        traces = extract_agent_traces([agent], current_step=4)

        self.assertEqual(len(traces), 1)
        self.assertNotIn("trace", traces[0])
        recent_traces = traces[0]["observation"]["recent_traces"]
        self.assertEqual(len(recent_traces), 1)
        self.assertNotIn("trace", recent_traces[0])
        self.assertEqual(recent_traces[0]["agent_id"], "advisor-older")
        self.assertNotIn("recent_traces", recent_traces[0]["observation"])
        self.assertLess(len(json.dumps(traces, ensure_ascii=False)), 4000)

    def test_build_llm_status_and_tick_payload(self) -> None:
        llm_status = build_llm_status(
            requested=True,
            configured=True,
            enabled=True,
            provider="openai_compatible",
            model_name="glm-4.7",
            reason=None,
        )
        payload = build_tick_payload(
            step=3,
            prices={"AAPL": 100.0},
            spreads={"AAPL": 0.1},
            trades=[],
            agent_values={"mm-1": 100000.0},
            news=[],
            agent_traces=[{"agent_id": "strategy-1"}],
            advisor_cards=[{"symbol": "AAPL", "action": "观望"}],
            advisor_history=[{"symbol": "AAPL", "action": "观望", "updated_step": 3}],
            llm_status=llm_status,
            runtime_status=build_runtime_status(
                state="running",
                stage="llm",
                current_step=3,
                completed_step=2,
                agent_id="strategy-1",
                llm_phase="strategy_think",
            ),
        )

        self.assertTrue(payload["llm_status"]["enabled"])
        self.assertEqual(payload["agent_traces"][0]["agent_id"], "strategy-1")
        self.assertEqual(payload["advisor_cards"][0]["symbol"], "AAPL")
        self.assertEqual(payload["advisor_history"][0]["updated_step"], 3)
        self.assertEqual(payload["step"], 3)
        self.assertEqual(payload["runtime_status"]["llm_phase"], "strategy_think")

    def test_extract_advisor_cards_flattens_latest_cards(self) -> None:
        class AdvisorStub:
            def get_latest_cards(self):
                return [{"symbol": "AAPL", "action": "观望"}]

        cards = extract_advisor_cards([AdvisorStub()])

        self.assertEqual(cards, [{"symbol": "AAPL", "action": "观望"}])

    def test_apply_trace_runtime_status_surfaces_llm_errors(self) -> None:
        llm_status = build_llm_status(
            requested=True,
            configured=True,
            enabled=True,
            provider="openai_compatible",
            model_name="glm-4.7-flash",
            reason=None,
        )

        updated = apply_trace_runtime_status(
            llm_status,
            [
                {
                    "agent_id": "strategy-1",
                    "errors": ["llm_error"],
                    "final_response": "LLM error: 429 overloaded",
                }
            ],
        )

        self.assertEqual(updated["reason"], "LLM error: 429 overloaded")

    def test_runtime_status_tracker_and_formatter_expose_active_phase(self) -> None:
        tracker = RuntimeStatusTracker(total_steps=12)
        tracker.update(
            state="running",
            stage="llm",
            current_step=5,
            completed_step=4,
            agent_id="news-agent-1",
            agent_type="NewsAgent",
            llm_phase="news_think",
            provider="openai_compatible",
            model_name="GLM-5",
            message="llm_invoke_started",
            last_event="llm_started",
            details={"messages": 2},
        )

        snapshot = tracker.heartbeat()
        formatted = format_runtime_status(snapshot)

        self.assertEqual(snapshot["state"], "running")
        self.assertEqual(snapshot["stage"], "llm")
        self.assertEqual(snapshot["current_step"], 5)
        self.assertEqual(snapshot["agent_id"], "news-agent-1")
        self.assertEqual(snapshot["llm_phase"], "news_think")
        self.assertIn("news-agent-1", formatted)
        self.assertIn("news_think", formatted)


if __name__ == "__main__":
    unittest.main()
