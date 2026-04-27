from __future__ import annotations

import os
import unittest

from tests._dependency_stubs import install

install()

from src.agents.ReActAgent import ReActAgent


class FakeResponse:
    def __init__(self, content: str = "", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class FakeTool:
    def __init__(self, name: str, required_args=None):
        self.name = name
        self.required_args = required_args or []
        self.calls = []

    def _run(self, **kwargs):
        for arg in self.required_args:
            if arg not in kwargs:
                raise TypeError(f"missing required argument: {arg}")
        self.calls.append(kwargs)
        return {"ok": True, "tool": self.name, "args": kwargs}


class FakeSubmitOrderTool(FakeTool):
    def _run(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "success": True,
            "order_id": "order-123",
            "symbol": kwargs.get("symbol"),
            "side": kwargs.get("side"),
            "order_type": kwargs.get("order_type"),
            "quantity": kwargs.get("quantity"),
            "price": kwargs.get("price"),
            "num_trades": 0,
        }


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.invocations = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    def invoke(self, messages):
        self.invocations.append(list(messages))
        if not self.responses:
            raise RuntimeError("no more fake responses configured")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class DemoReActAgent(ReActAgent):
    def observe(self):
        return {"symbol": "AAPL", "price": 100.0}


class Step4ReActToolCallTests(unittest.TestCase):
    def test_single_tool_call_executes_and_records_trace(self) -> None:
        tool = FakeTool("submit_order", required_args=["symbol", "side"])
        llm = FakeLLM(
            [
                FakeResponse(
                    content="准备下单",
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "submit_order",
                            "args": {"symbol": "AAPL", "side": "buy"},
                        }
                    ],
                ),
                FakeResponse(content="已完成下单"),
            ]
        )
        agent = DemoReActAgent(
            agent_id="react-1",
            exchange=object(),
            symbols=["AAPL"],
            tools=[tool],
            llm=llm,
        )

        agent.step()

        trace = agent.get_last_trace()
        self.assertEqual(len(tool.calls), 1)
        self.assertEqual(trace["tool_results"][0]["success"], True)
        self.assertEqual(trace["final_response"], "已完成下单")

    def test_multiple_tool_calls_execute_in_sequence(self) -> None:
        first_tool = FakeTool("first_tool")
        second_tool = FakeTool("second_tool")
        llm = FakeLLM(
            [
                FakeResponse(
                    content="开始",
                    tool_calls=[
                        {"id": "c1", "name": "first_tool", "args": {"value": 1}},
                        {"id": "c2", "name": "second_tool", "args": {"value": 2}},
                    ],
                ),
                FakeResponse(content="全部完成"),
            ]
        )
        agent = DemoReActAgent(
            agent_id="react-2",
            exchange=object(),
            symbols=["AAPL"],
            tools=[first_tool, second_tool],
            llm=llm,
        )

        agent.step()

        trace = agent.get_last_trace()
        self.assertEqual(len(first_tool.calls), 1)
        self.assertEqual(len(second_tool.calls), 1)
        self.assertEqual(len(trace["tool_calls"]), 2)
        self.assertEqual(trace["final_response"], "全部完成")

    def test_unknown_tool_is_captured_without_crashing(self) -> None:
        llm = FakeLLM(
            [
                FakeResponse(
                    content="调用未知工具",
                    tool_calls=[{"id": "c1", "name": "missing_tool", "args": {}}],
                ),
                FakeResponse(content="已安全结束"),
            ]
        )
        agent = DemoReActAgent(
            agent_id="react-3",
            exchange=object(),
            symbols=["AAPL"],
            tools=[],
            llm=llm,
        )

        agent.step()

        trace = agent.get_last_trace()
        self.assertFalse(trace["tool_results"][0]["success"])
        self.assertEqual(trace["tool_results"][0]["error"], "unknown tool")
        self.assertEqual(trace["final_response"], "已安全结束")

    def test_missing_tool_arguments_are_reported(self) -> None:
        tool = FakeTool("submit_order", required_args=["symbol", "side"])
        llm = FakeLLM(
            [
                FakeResponse(
                    content="参数不完整",
                    tool_calls=[
                        {
                            "id": "c1",
                            "name": "submit_order",
                            "args": {"symbol": "AAPL"},
                        }
                    ],
                ),
                FakeResponse(content="结束"),
            ]
        )
        agent = DemoReActAgent(
            agent_id="react-4",
            exchange=object(),
            symbols=["AAPL"],
            tools=[tool],
            llm=llm,
        )

        agent.step()

        trace = agent.get_last_trace()
        self.assertFalse(trace["tool_results"][0]["success"])
        self.assertIn("missing required argument: side", trace["tool_results"][0]["error"])

    def test_no_tool_call_still_records_trace(self) -> None:
        llm = FakeLLM([FakeResponse(content="保持观望")])
        agent = DemoReActAgent(
            agent_id="react-5",
            exchange=object(),
            symbols=["AAPL"],
            tools=[],
            llm=llm,
        )

        agent.step()

        trace = agent.get_last_trace()
        self.assertEqual(trace["tool_calls"], [])
        self.assertEqual(trace["tool_results"], [])
        self.assertEqual(trace["final_response"], "保持观望")

    def test_submit_order_tool_call_is_exposed_as_submit_action(self) -> None:
        tool = FakeSubmitOrderTool("submit_order")
        llm = FakeLLM(
            [
                FakeResponse(
                    content="准备下单",
                    tool_calls=[
                        {
                            "id": "submit-1",
                            "name": "submit_order",
                            "args": {
                                "symbol": "AAPL",
                                "side": "buy",
                                "quantity": 10,
                                "order_type": "limit",
                                "price": 101.5,
                            },
                        }
                    ],
                ),
                FakeResponse(content="订单已提交，继续观察成交情况"),
            ]
        )
        agent = DemoReActAgent(
            agent_id="react-6",
            exchange=object(),
            symbols=["AAPL"],
            tools=[tool],
            llm=llm,
        )

        agent.step()

        trace = agent.get_last_trace()
        self.assertEqual(trace["final_action"], "submit_order")
        self.assertEqual(trace["order_id"], "order-123")
        self.assertEqual(trace["num_trades"], 0)
        self.assertEqual(trace["parsed_action"]["symbol"], "AAPL")
        self.assertEqual(trace["parsed_action"]["side"], "buy")

    def test_runtime_status_callback_receives_llm_phase_events(self) -> None:
        events = []
        llm = FakeLLM([FakeResponse(content="保持观望")])
        agent = DemoReActAgent(
            agent_id="react-7",
            exchange=object(),
            symbols=["AAPL"],
            tools=[],
            llm=llm,
            runtime_status_callback=events.append,
        )

        agent.step()

        self.assertEqual([event["event"] for event in events], ["llm_started", "llm_finished"])
        self.assertEqual(events[0]["phase"], "initial_think")
        self.assertEqual(events[0]["agent_id"], "react-7")
        self.assertEqual(events[1]["phase"], "initial_think")

    def test_retryable_llm_error_is_retried_once(self) -> None:
        original_retries = os.environ.get("LLM_MAX_RETRIES")
        original_backoff = os.environ.get("LLM_RETRY_BACKOFF_S")
        try:
            os.environ["LLM_MAX_RETRIES"] = "1"
            os.environ["LLM_RETRY_BACKOFF_S"] = "0"
            events = []
            llm = FakeLLM(
                [
                    TimeoutError("Request timed out."),
                    FakeResponse(content="重试后成功"),
                ]
            )
            agent = DemoReActAgent(
                agent_id="react-8",
                exchange=object(),
                symbols=["AAPL"],
                tools=[],
                llm=llm,
                runtime_status_callback=events.append,
            )

            agent.step()

            self.assertEqual(len(llm.invocations), 2)
            self.assertEqual(agent.get_last_trace()["final_response"], "重试后成功")
            self.assertEqual(
                [event["event"] for event in events],
                ["llm_started", "llm_retrying", "llm_started", "llm_finished"],
            )
        finally:
            if original_retries is None:
                os.environ.pop("LLM_MAX_RETRIES", None)
            else:
                os.environ["LLM_MAX_RETRIES"] = original_retries
            if original_backoff is None:
                os.environ.pop("LLM_RETRY_BACKOFF_S", None)
            else:
                os.environ["LLM_RETRY_BACKOFF_S"] = original_backoff


if __name__ == "__main__":
    unittest.main()
