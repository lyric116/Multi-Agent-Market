from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence


@dataclass(slots=True)
class LLMStartConfig:
    enable_llm_agents: bool = False
    enable_news_agent: bool = True
    enable_risk_agent: bool = False
    enable_evaluator_agent: bool = False
    enable_advisor_agent: bool = True
    llm_allow_live_trading: bool = True
    llm_max_tool_calls: int = 5

    @classmethod
    def from_request(cls, request: Any) -> "LLMStartConfig":
        return cls(
            enable_llm_agents=bool(getattr(request, "enable_llm_agents", False)),
            enable_news_agent=bool(getattr(request, "enable_news_agent", True)),
            enable_risk_agent=bool(getattr(request, "enable_risk_agent", False)),
            enable_evaluator_agent=bool(
                getattr(request, "enable_evaluator_agent", False)
            ),
            enable_advisor_agent=bool(
                getattr(request, "enable_advisor_agent", True)
            ),
            llm_allow_live_trading=bool(
                getattr(request, "llm_allow_live_trading", True)
            ),
            llm_max_tool_calls=max(1, int(getattr(request, "llm_max_tool_calls", 5))),
        )


def build_llm_status(
    *,
    requested: bool,
    configured: bool,
    enabled: bool,
    provider: str,
    model_name: str | None,
    reason: str | None = None,
) -> Dict[str, Any]:
    return {
        "requested": requested,
        "configured": configured,
        "enabled": enabled,
        "provider": provider,
        "model_name": model_name,
        "reason": reason,
    }


def filter_live_trading_tools(
    tools: Sequence[Any], *, allow_live_trading: bool
) -> List[Any]:
    if allow_live_trading:
        return list(tools)
    return [tool for tool in tools if getattr(tool, "name", "") != "submit_order"]


def extract_agent_traces(agents: Iterable[Any], current_step: int) -> List[Dict[str, Any]]:
    traces: List[Dict[str, Any]] = []
    for agent in agents:
        trace_getter = getattr(agent, "get_last_trace", None)
        if not callable(trace_getter):
            continue
        trace = trace_getter() or {}
        if not trace:
            continue
        traces.append(
            {
                "tick": current_step,
                "trace_step": trace.get("step"),
                "agent_id": trace.get("agent_id") or getattr(agent, "agent_id", ""),
                "agent_type": agent.__class__.__name__,
                "provider": trace.get("provider"),
                "model_name": trace.get("model_name"),
                "initial_thought": trace.get("initial_thought"),
                "final_action": trace.get("final_action"),
                "final_response": trace.get("final_response"),
                "errors": trace.get("errors", []),
                "tool_calls": trace.get("tool_calls", []),
                "tool_results": trace.get("tool_results", []),
                "observation": trace.get("observation", {}),
                "parsed_action": trace.get("parsed_action"),
                "order_id": trace.get("order_id"),
                "num_trades": trace.get("num_trades"),
                "trace": trace,
            }
        )
    return traces


def extract_advisor_cards(agents: Iterable[Any]) -> List[Dict[str, Any]]:
    cards: List[Dict[str, Any]] = []
    for agent in agents:
        card_getter = getattr(agent, "get_latest_cards", None)
        if not callable(card_getter):
            continue
        for card in card_getter() or []:
            cards.append(dict(card))
    return cards


def apply_trace_runtime_status(
    llm_status: Dict[str, Any], agent_traces: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    updated = dict(llm_status)
    if not updated.get("requested"):
        return updated
    if updated.get("reason") and not updated.get("enabled"):
        return updated

    for trace in agent_traces:
        final_response = str(trace.get("final_response") or "")
        errors = trace.get("errors") or []
        if "llm_error" in errors or final_response.startswith("LLM error"):
            updated["reason"] = final_response or "llm_error"
            return updated
    return updated


def build_tick_payload(
    *,
    step: int,
    prices: Dict[str, float],
    spreads: Dict[str, float],
    trades: List[Dict[str, Any]],
    agent_values: Dict[str, float],
    news: List[Dict[str, Any]],
    agent_traces: List[Dict[str, Any]],
    advisor_cards: List[Dict[str, Any]],
    advisor_history: List[Dict[str, Any]],
    llm_status: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "type": "tick",
        "step": step,
        "prices": prices,
        "spreads": spreads,
        "trades": trades,
        "agent_values": agent_values,
        "news": news,
        "agent_traces": agent_traces,
        "advisor_cards": advisor_cards,
        "advisor_history": advisor_history,
        "llm_status": llm_status,
    }
