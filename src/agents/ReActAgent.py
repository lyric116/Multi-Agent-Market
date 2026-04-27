"""
ReAct Agent 基类

每个 Agent 每步执行：observe() → think() → act()
通过可插拔 LLM Provider + LangChain 实现 tool calling 推理。
"""

from __future__ import annotations

import json
import time
from abc import abstractmethod
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from .BaseAgent import BaseAgent
from .llm_factory import (
    ChatModelFactory,
    LLMConfig,
    get_llm_invoke_max_retries,
    get_llm_retry_backoff_s,
)
from ..utils.logger import setup_logger

if TYPE_CHECKING:
    from ..environment.event_hub import EventHub
    from ..market.models.exchange import Exchange

logger = setup_logger(__name__)

_RETRYABLE_LLM_ERROR_NAMES = {
    "APITimeoutError",
    "APIConnectionError",
    "RateLimitError",
    "InternalServerError",
    "ReadTimeout",
    "ConnectTimeout",
    "TimeoutException",
}
_RETRYABLE_LLM_ERROR_MARKERS = (
    "timed out",
    "timeout",
    "rate limit",
    "too many requests",
    "connection reset",
    "connection aborted",
    "connection refused",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "429",
    "502",
    "503",
    "504",
)


class ReActAgent(BaseAgent):
    """
    基于 ReAct 循环的 Agent 基类

    每步执行：
        observe() → 收集观察到的上下文
        think(observation) → 调用 LLM 推理
        act(thought) → 解析并执行 tool 调用
    """

    def __init__(
        self,
        agent_id: str,
        exchange: "Exchange",
        symbols: List[str],
        tools: List[BaseTool],
        memory_store: Optional[Any] = None,
        model_provider: str = "minimax",
        model_name: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 512,
        max_tool_calls: int = 3,
        llm: Optional[Any] = None,
        llm_config: Optional[LLMConfig] = None,
        runtime_status_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        """
        初始化 ReAct Agent

        Args:
            agent_id: Agent 唯一标识
            exchange: 交易所实例
            symbols: 交易股票列表
            tools: LangChain tool 列表
            memory_store: 记忆存储（可选）
            model_provider: LLM 提供方，例如 minimax/openai/deepseek
            model_name: 模型名；不传时按 provider 默认值或环境变量解析
            temperature: 采样温度
            max_tokens: 最大生成 token 数
            max_tool_calls: 单轮 ReAct 最多执行的工具调用次数
            llm: 可直接注入的 LangChain chat model
            llm_config: 通用 LLM 配置
            runtime_status_callback: 运行时状态回调（可选）
        """
        super().__init__(agent_id, exchange, symbols, memory_store)
        self.model_provider = model_provider
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_tool_calls = max_tool_calls
        self.tools = tools
        self._tool_registry = {
            tool.name: tool for tool in tools if getattr(tool, "name", None)
        }

        # 初始化 LLM
        self.llm_config = (
            llm_config
            or LLMConfig(
                provider=model_provider,
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        self.llm = llm or ChatModelFactory.create(self.llm_config)
        resolved = self.llm_config.resolved()
        self.model_provider = resolved.provider
        self.model_name = resolved.model_name

        # 绑定 tools
        self.llm_with_tools = self.llm.bind_tools(tools)

        # Agent 自己的观察缓存
        self._last_observation: Dict[str, Any] = {}
        self._last_messages: List[Any] = []
        self._last_llm_response: Optional[Any] = None
        self._last_trace: Dict[str, Any] = {}
        self.runtime_status_callback = runtime_status_callback
        self.llm_invoke_max_retries = get_llm_invoke_max_retries()
        self.llm_retry_backoff_s = get_llm_retry_backoff_s()

    def _emit_runtime_status(self, event: str, **payload: Any) -> None:
        callback = getattr(self, "runtime_status_callback", None)
        if not callable(callback):
            return

        try:
            callback(
                {
                    "event": event,
                    "step": self.step_count,
                    "agent_id": self.agent_id,
                    "agent_type": self.__class__.__name__,
                    "provider": self.model_provider,
                    "model_name": self.model_name,
                    **payload,
                }
            )
        except Exception:
            logger.debug(
                "Runtime status callback failed: agent=%s event=%s",
                self.agent_id,
                event,
                exc_info=True,
            )

    def _invoke_llm(self, messages: List[Any], *, phase: str) -> Any:
        started_at = time.perf_counter()
        max_attempts = max(1, int(self.llm_invoke_max_retries) + 1)
        last_exc: Exception | None = None

        for attempt in range(1, max_attempts + 1):
            self._emit_runtime_status(
                "llm_started",
                phase=phase,
                messages=len(messages),
                attempt=attempt,
                max_attempts=max_attempts,
            )
            logger.info(
                "LLM invoke started: agent=%s step=%s phase=%s provider=%s model=%s messages=%s attempt=%s/%s",
                self.agent_id,
                self.step_count,
                phase,
                self.model_provider,
                self.model_name,
                len(messages),
                attempt,
                max_attempts,
            )
            try:
                response = self.llm_with_tools.invoke(messages)
            except Exception as exc:
                last_exc = exc
                elapsed_s = time.perf_counter() - started_at
                retryable = self._is_retryable_llm_error(exc)
                if attempt < max_attempts and retryable:
                    self._emit_runtime_status(
                        "llm_retrying",
                        phase=phase,
                        elapsed_s=round(elapsed_s, 3),
                        error=str(exc),
                        attempt=attempt,
                        max_attempts=max_attempts,
                        retry_in_s=self.llm_retry_backoff_s,
                    )
                    logger.warning(
                        "LLM invoke retry scheduled: agent=%s step=%s phase=%s provider=%s model=%s attempt=%s/%s elapsed_s=%.3f retry_in_s=%.2f error=%s",
                        self.agent_id,
                        self.step_count,
                        phase,
                        self.model_provider,
                        self.model_name,
                        attempt,
                        max_attempts,
                        elapsed_s,
                        self.llm_retry_backoff_s,
                        exc,
                    )
                    if self.llm_retry_backoff_s > 0:
                        time.sleep(self.llm_retry_backoff_s)
                    continue

                self._emit_runtime_status(
                    "llm_failed",
                    phase=phase,
                    elapsed_s=round(elapsed_s, 3),
                    error=str(exc),
                    attempt=attempt,
                    max_attempts=max_attempts,
                )
                logger.exception(
                    "LLM invoke failed: agent=%s step=%s phase=%s provider=%s model=%s elapsed_s=%.3f attempt=%s/%s error=%s",
                    self.agent_id,
                    self.step_count,
                    phase,
                    self.model_provider,
                    self.model_name,
                    elapsed_s,
                    attempt,
                    max_attempts,
                    exc,
                )
                raise

            content = getattr(response, "content", "")
            content_chars = len(content) if isinstance(content, str) else len(str(content or ""))
            total_elapsed_s = time.perf_counter() - started_at
            self._emit_runtime_status(
                "llm_finished",
                phase=phase,
                elapsed_s=round(total_elapsed_s, 3),
                tool_calls=len(self._extract_tool_calls(response)),
                content_chars=content_chars,
                attempt=attempt,
                max_attempts=max_attempts,
            )
            logger.info(
                "LLM invoke finished: agent=%s step=%s phase=%s elapsed_s=%.3f tool_calls=%s content_chars=%s attempt=%s/%s",
                self.agent_id,
                self.step_count,
                phase,
                total_elapsed_s,
                len(self._extract_tool_calls(response)),
                content_chars,
                attempt,
                max_attempts,
            )
            return response

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("LLM invoke failed without response")

    def _is_retryable_llm_error(self, exc: Exception) -> bool:
        name = exc.__class__.__name__
        if name in _RETRYABLE_LLM_ERROR_NAMES:
            return True
        message = str(exc).lower()
        return any(marker in message for marker in _RETRYABLE_LLM_ERROR_MARKERS)

    @abstractmethod
    def observe(self) -> Dict[str, Any]:
        """
        收集当前观察到的上下文（市场数据、新闻、记忆等）

        Returns:
            dict: 观察结果
        """
        pass

    def think(self, observation: Dict[str, Any]) -> str:
        """
        调用 LLM 进行推理，返回思考字符串

        Args:
            observation: observe() 返回的观察数据

        Returns:
            str: LLM 的原始输出文本
        """
        system_prompt = self.get_system_prompt()
        user_prompt = self.format_observation(observation)

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        try:
            response = self._invoke_llm(messages, phase="initial_think")
            self._last_messages = list(messages)
            self._last_llm_response = response
            return response.content or ""
        except Exception as e:
            self.log(f"LLM 调用失败: {e}", meta={"event": "llm_error"})
            self._last_messages = list(messages)
            self._last_llm_response = None
            return f"LLM error: {e}"

    def act(self, thought: str) -> None:
        """
        解析 LLM 输出并执行 tool 调用

        默认实现处理 tool_calls。如果 LLM 没有发起 tool 调用，
        子类可override此方法自定义行为。

        Args:
            thought: LLM 输出文本
        """
        response = self._last_llm_response
        trace: Dict[str, Any] = {
            "step": self.step_count,
            "agent_id": self.agent_id,
            "provider": self.model_provider,
            "model_name": self.model_name,
            "observation": self._last_observation,
            "initial_thought": thought,
            "tool_calls": [],
            "tool_results": [],
            "errors": [],
            "final_response": thought,
        }

        if response is None:
            trace["errors"].append("missing_llm_response")
            self._record_trace(trace)
            return

        messages = list(self._last_messages)
        current_response = response
        executed_calls = 0

        while True:
            tool_calls = self._extract_tool_calls(current_response)
            if not tool_calls:
                trace["final_response"] = current_response.content or thought
                trace["final_action"] = "respond"
                trade_fields = self._derive_trade_trace_fields(trace)
                if trade_fields:
                    trace.update(trade_fields)
                self._last_llm_response = current_response
                self._last_messages = list(messages)
                self._record_trace(trace)
                return

            messages.append(current_response)
            for tool_call in tool_calls:
                if executed_calls >= self.max_tool_calls:
                    trace["errors"].append("max_tool_calls_exceeded")
                    trace["final_action"] = "tool_call_limit_reached"
                    self._last_llm_response = current_response
                    self._last_messages = list(messages)
                    self._record_trace(trace)
                    return

                trace["tool_calls"].append(tool_call)
                result = self._execute_tool_call(tool_call)
                trace["tool_results"].append(result)
                messages.append(self._build_tool_message(tool_call, result))
                executed_calls += 1

            try:
                current_response = self._invoke_llm(messages, phase="tool_followup")
            except Exception as exc:
                trace["errors"].append(f"llm_followup_error:{exc}")
                trace["final_action"] = "tool_call_followup_failed"
                self._last_llm_response = None
                self._last_messages = list(messages)
                self._record_trace(trace)
                return

    def _extract_tool_calls(self, response: Any) -> List[Dict[str, Any]]:
        """统一解析不同 provider 返回的 tool_calls 格式。"""
        if response is None:
            return []

        raw_tool_calls = getattr(response, "tool_calls", None)
        if raw_tool_calls is None and hasattr(response, "additional_kwargs"):
            raw_tool_calls = (response.additional_kwargs or {}).get("tool_calls")
        if not raw_tool_calls:
            return []

        normalized_calls: List[Dict[str, Any]] = []
        for index, tool_call in enumerate(raw_tool_calls, start=1):
            function_payload = tool_call.get("function", {}) if isinstance(tool_call, dict) else {}
            name = (
                tool_call.get("name")
                if isinstance(tool_call, dict)
                else None
            ) or function_payload.get("name")
            call_id = (
                tool_call.get("id")
                if isinstance(tool_call, dict)
                else None
            ) or f"tool_call_{index}"
            args: Any = {}
            if isinstance(tool_call, dict):
                args = tool_call.get("args")
                if args is None:
                    args = tool_call.get("arguments")
                if args is None:
                    args = function_payload.get("arguments", {})

            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw_arguments": args}
            if args is None:
                args = {}
            if not isinstance(args, dict):
                args = {"value": args}

            normalized_calls.append(
                {
                    "id": call_id,
                    "name": name or "",
                    "args": args,
                }
            )

        return normalized_calls

    def _execute_tool_call(self, tool_call: Dict[str, Any]) -> Dict[str, Any]:
        """执行一次工具调用，并统一包装结果。"""
        tool_name = tool_call.get("name", "")
        tool_args = tool_call.get("args", {})
        tool = self._tool_registry.get(tool_name)

        if tool is None:
            return {
                "success": False,
                "tool_call_id": tool_call.get("id"),
                "tool_name": tool_name,
                "args": tool_args,
                "error": "unknown tool",
            }

        try:
            if hasattr(tool, "invoke"):
                try:
                    result = tool.invoke(tool_args)
                except TypeError:
                    result = tool._run(**tool_args)
            else:
                result = tool._run(**tool_args)
            return {
                "success": True,
                "tool_call_id": tool_call.get("id"),
                "tool_name": tool_name,
                "args": tool_args,
                "result": result,
            }
        except Exception as exc:
            return {
                "success": False,
                "tool_call_id": tool_call.get("id"),
                "tool_name": tool_name,
                "args": tool_args,
                "error": str(exc),
            }

    def _build_tool_message(
        self, tool_call: Dict[str, Any], result: Dict[str, Any]
    ) -> ToolMessage:
        """将工具结果包装回 LangChain tool message。"""
        return ToolMessage(
            content=json.dumps(result, ensure_ascii=False, default=str),
            tool_call_id=tool_call.get("id"),
            name=tool_call.get("name"),
        )

    def _derive_trade_trace_fields(
        self, trace: Dict[str, Any]
    ) -> Dict[str, Any] | None:
        submit_attempt: Dict[str, Any] | None = None

        for result in trace.get("tool_results", []):
            if result.get("tool_name") != "submit_order":
                continue

            submit_attempt = result
            tool_args = result.get("args") or {}
            tool_result = result.get("result")
            payload = tool_result if isinstance(tool_result, dict) else {}
            if not (result.get("success") and payload.get("success")):
                continue

            return {
                "final_action": "submit_order",
                "parsed_action": {
                    "symbol": payload.get("symbol") or tool_args.get("symbol"),
                    "side": payload.get("side") or tool_args.get("side"),
                    "order_type": payload.get("order_type") or tool_args.get("order_type"),
                    "quantity": payload.get("quantity") or tool_args.get("quantity"),
                    "price": payload.get("price"),
                },
                "order_id": payload.get("order_id"),
                "num_trades": payload.get("num_trades"),
            }

        if submit_attempt is None:
            return None

        tool_args = submit_attempt.get("args") or {}
        tool_result = submit_attempt.get("result")
        payload = tool_result if isinstance(tool_result, dict) else {}
        error = (
            payload.get("reject_reason")
            or payload.get("error")
            or submit_attempt.get("error")
            or "submit_order_failed"
        )
        return {
            "final_action": "order_error",
            "parsed_action": {
                "symbol": payload.get("symbol") or tool_args.get("symbol"),
                "side": payload.get("side") or tool_args.get("side"),
                "order_type": payload.get("order_type") or tool_args.get("order_type"),
                "quantity": payload.get("quantity") or tool_args.get("quantity"),
                "price": payload.get("price", tool_args.get("price")),
            },
            "errors": [*trace.get("errors", []), str(error)],
        }

    def _record_trace(self, trace: Dict[str, Any]) -> None:
        self._last_trace = trace

    def get_last_trace(self) -> Dict[str, Any]:
        return dict(getattr(self, "_last_trace", {}))

    def step(self) -> None:
        """执行一步 ReAct 循环"""
        self.step_count += 1
        observation = self.observe()
        self._last_observation = observation
        thought = self.think(observation)
        self.act(thought)

    def get_system_prompt(self) -> str:
        """
        返回系统提示词。子类可override自定义。

        Returns:
            str: 系统提示词
        """
        return (
            "你是一个专业的股票交易Agent。你可以通过工具查询市场数据、下单、读取新闻和记忆。\n"
            "你的推理应该基于客观数据，遵循严格的风控规则。\n"
            "请用中文回答。"
        )

    def format_observation(self, observation: Dict[str, Any]) -> str:
        """
        将观察数据格式化为字符串输入给 LLM

        Args:
            observation: observe() 返回的 dict

        Returns:
            str: 格式化的字符串
        """
        lines = ["=== 当前市场观察 ==="]
        for key, value in observation.items():
            lines.append(f"[{key}]: {value}")
        lines.append("\n请基于以上信息做出交易决策，并说明理由。")
        return "\n".join(lines)

    def record_simple_trace(
        self,
        *,
        final_action: str,
        final_response: str,
        thought: Optional[str] = None,
        errors: Optional[List[str]] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        tool_results: Optional[List[Dict[str, Any]]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        trace = {
            "step": getattr(self, "step_count", 0),
            "agent_id": self.agent_id,
            "provider": getattr(self, "model_provider", None),
            "model_name": getattr(self, "model_name", None),
            "observation": getattr(self, "_last_observation", {}),
            "initial_thought": thought if thought is not None else final_response,
            "tool_calls": tool_calls or [],
            "tool_results": tool_results or [],
            "errors": errors or [],
            "final_response": final_response,
            "final_action": final_action,
        }
        if extra:
            trace.update(extra)
        self._record_trace(trace)
