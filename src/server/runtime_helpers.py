from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence

_MISSING = object()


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


def build_runtime_status(
    *,
    state: str = "idle",
    stage: str = "idle",
    total_steps: int | None = None,
    current_step: int = 0,
    completed_step: int = 0,
    agent_id: str | None = None,
    agent_type: str | None = None,
    llm_phase: str | None = None,
    provider: str | None = None,
    model_name: str | None = None,
    message: str | None = None,
    last_event: str | None = None,
    details: Dict[str, Any] | None = None,
    phase_started_at: float | None = None,
    updated_at: float | None = None,
    heartbeat_at: float | None = None,
    now: float | None = None,
) -> Dict[str, Any]:
    ts = time.time() if now is None else now
    phase_ts = ts if phase_started_at is None else phase_started_at
    updated_ts = ts if updated_at is None else updated_at
    heartbeat_ts = ts if heartbeat_at is None else heartbeat_at
    phase_elapsed = max(0.0, ts - phase_ts)
    update_age = max(0.0, ts - updated_ts)
    heartbeat_age = max(0.0, ts - heartbeat_ts)
    return {
        "state": state,
        "stage": stage,
        "total_steps": total_steps,
        "current_step": current_step,
        "completed_step": completed_step,
        "agent_id": agent_id,
        "agent_type": agent_type,
        "llm_phase": llm_phase,
        "provider": provider,
        "model_name": model_name,
        "message": message,
        "last_event": last_event,
        "details": dict(details or {}),
        "phase_started_at": phase_ts,
        "updated_at": updated_ts,
        "heartbeat_at": heartbeat_ts,
        "phase_elapsed_s": round(phase_elapsed, 3),
        "update_age_s": round(update_age, 3),
        "heartbeat_age_s": round(heartbeat_age, 3),
    }


class RuntimeStatusTracker:
    def __init__(self, *, total_steps: int | None = None) -> None:
        self._lock = threading.Lock()
        self._status = build_runtime_status(total_steps=total_steps)

    def _snapshot_unlocked(self, now: float | None = None) -> Dict[str, Any]:
        ts = time.time() if now is None else now
        return build_runtime_status(
            state=self._status.get("state", "idle"),
            stage=self._status.get("stage", "idle"),
            total_steps=self._status.get("total_steps"),
            current_step=int(self._status.get("current_step") or 0),
            completed_step=int(self._status.get("completed_step") or 0),
            agent_id=self._status.get("agent_id"),
            agent_type=self._status.get("agent_type"),
            llm_phase=self._status.get("llm_phase"),
            provider=self._status.get("provider"),
            model_name=self._status.get("model_name"),
            message=self._status.get("message"),
            last_event=self._status.get("last_event"),
            details=dict(self._status.get("details") or {}),
            phase_started_at=self._status.get("phase_started_at"),
            updated_at=self._status.get("updated_at"),
            heartbeat_at=self._status.get("heartbeat_at"),
            now=ts,
        )

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()

    def heartbeat(self) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            self._status["heartbeat_at"] = now
            return self._snapshot_unlocked(now)

    def update(
        self,
        *,
        state: str | None = None,
        stage: str | None = None,
        total_steps: int | None | object = _MISSING,
        current_step: int | None = None,
        completed_step: int | None = None,
        agent_id: str | None | object = _MISSING,
        agent_type: str | None | object = _MISSING,
        llm_phase: str | None | object = _MISSING,
        provider: str | None | object = _MISSING,
        model_name: str | None | object = _MISSING,
        message: str | None | object = _MISSING,
        last_event: str | None = None,
        details: Dict[str, Any] | None | object = _MISSING,
    ) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            previous = self._status
            current = dict(previous)

            if state is not None:
                current["state"] = state
            if stage is not None:
                current["stage"] = stage
            if total_steps is not _MISSING:
                current["total_steps"] = total_steps
            if current_step is not None:
                current["current_step"] = current_step
            if completed_step is not None:
                current["completed_step"] = completed_step
            if agent_id is not _MISSING:
                current["agent_id"] = agent_id
            if agent_type is not _MISSING:
                current["agent_type"] = agent_type
            if llm_phase is not _MISSING:
                current["llm_phase"] = llm_phase
            if provider is not _MISSING:
                current["provider"] = provider
            if model_name is not _MISSING:
                current["model_name"] = model_name
            if message is not _MISSING:
                current["message"] = message
            if details is not _MISSING:
                current["details"] = dict(details or {})
            if last_event is not None:
                current["last_event"] = last_event

            context_changed = any(
                current.get(key) != previous.get(key)
                for key in (
                    "state",
                    "stage",
                    "current_step",
                    "completed_step",
                    "agent_id",
                    "agent_type",
                    "llm_phase",
                    "provider",
                    "model_name",
                    "message",
                    "details",
                )
            )
            current["updated_at"] = now
            current["heartbeat_at"] = previous.get("heartbeat_at", now)
            current["phase_started_at"] = (
                now if context_changed else previous.get("phase_started_at", now)
            )
            self._status = current
            return self._snapshot_unlocked(now)


def format_runtime_status(status: Dict[str, Any]) -> str:
    return (
        "state={state} stage={stage} current_step={current_step}/{total_steps} "
        "completed_step={completed_step} agent={agent_id} agent_type={agent_type} "
        "llm_phase={llm_phase} phase_elapsed_s={phase_elapsed_s:.1f} "
        "update_age_s={update_age_s:.1f} message={message}"
    ).format(
        state=status.get("state", "idle"),
        stage=status.get("stage", "idle"),
        current_step=status.get("current_step", 0),
        total_steps=status.get("total_steps") or "?",
        completed_step=status.get("completed_step", 0),
        agent_id=status.get("agent_id") or "-",
        agent_type=status.get("agent_type") or "-",
        llm_phase=status.get("llm_phase") or "-",
        phase_elapsed_s=float(status.get("phase_elapsed_s") or 0.0),
        update_age_s=float(status.get("update_age_s") or 0.0),
        message=status.get("message") or "-",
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


def _clone_runtime_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clone_runtime_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clone_runtime_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _compact_trace_for_context(trace: Mapping[str, Any]) -> Dict[str, Any]:
    observation = trace.get("observation") or {}
    symbol = None
    if isinstance(observation, Mapping):
        raw_symbol = observation.get("symbol")
        if raw_symbol is not None:
            symbol = str(raw_symbol)

    compact_observation: Dict[str, Any] = {}
    if symbol:
        compact_observation["symbol"] = symbol

    return {
        "tick": trace.get("tick"),
        "trace_step": trace.get("trace_step") or trace.get("step"),
        "agent_id": trace.get("agent_id"),
        "agent_type": trace.get("agent_type"),
        "provider": trace.get("provider"),
        "model_name": trace.get("model_name"),
        "final_action": trace.get("final_action"),
        "final_response": trace.get("final_response"),
        "errors": list(trace.get("errors") or []),
        "parsed_action": _clone_runtime_value(trace.get("parsed_action")),
        "observation": compact_observation,
    }


def _sanitize_trace_observation(observation: Any) -> Dict[str, Any]:
    if not isinstance(observation, Mapping):
        return {}

    sanitized: Dict[str, Any] = {}
    for key, value in observation.items():
        if key == "recent_traces":
            recent_traces = list(value or []) if isinstance(value, Sequence) else []
            sanitized[key] = [
                _compact_trace_for_context(trace)
                for trace in recent_traces[-12:]
                if isinstance(trace, Mapping)
            ]
            continue
        sanitized[str(key)] = _clone_runtime_value(value)
    return sanitized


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
                "observation": _sanitize_trace_observation(
                    trace.get("observation", {})
                ),
                "parsed_action": trace.get("parsed_action"),
                "order_id": trace.get("order_id"),
                "num_trades": trace.get("num_trades"),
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
    runtime_status: Dict[str, Any],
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
        "runtime_status": runtime_status,
    }
