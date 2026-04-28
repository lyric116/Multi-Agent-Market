"""
FastAPI 后端 — 仿真 WebSocket 实时推送

运行方式（项目根目录下）：
    python -m src.server.main
或（安装后）：
    uvicorn src.server.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections import deque
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ..utils.logger import setup_logger
from .runtime_helpers import (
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

# 加载 .env（从 src/server/.env 向上两级找到项目根）
_server_dir = Path(__file__).resolve().parent
_project_root = _server_dir.parent.parent
_env_file = _project_root / ".env"
load_dotenv(_env_file, override=True)

logger = setup_logger(__name__)


def _patch_uvicorn_protocol_keepalive(protocol_cls: Any) -> bool:
    if protocol_cls is None or getattr(protocol_cls, "_multiagent_keepalive_patch", False):
        return False

    original_init = protocol_cls.__init__

    def patched_init(self, config, server_state, app_state, _loop=None):
        if (
            getattr(config, "ws_ping_interval", None) == 20.0
            and getattr(config, "ws_ping_timeout", None) == 20.0
        ):
            config.ws_ping_interval = None
            config.ws_ping_timeout = None
        return original_init(self, config, server_state, app_state, _loop)

    protocol_cls.__init__ = patched_init
    protocol_cls._multiagent_keepalive_patch = True
    return True


def _patch_uvicorn_websocket_keepalive() -> bool:
    patched = False
    try:
        from uvicorn.protocols.websockets.websockets_impl import WebSocketProtocol

        patched = _patch_uvicorn_protocol_keepalive(WebSocketProtocol) or patched
    except Exception:
        pass

    try:
        from uvicorn.protocols.websockets.websockets_sansio_impl import (
            WebSocketsSansIOProtocol,
        )

        patched = _patch_uvicorn_protocol_keepalive(WebSocketsSansIOProtocol) or patched
    except Exception:
        pass

    return patched


_UVICORN_KEEPALIVE_PATCHED = _patch_uvicorn_websocket_keepalive()
if _UVICORN_KEEPALIVE_PATCHED:
    logger.info("Patched uvicorn websocket keepalive defaults to avoid concurrent ping writes")


def _default_llm_status() -> Dict[str, Any]:
    return build_llm_status(
        requested=False,
        configured=False,
        enabled=False,
        provider="",
        model_name=None,
        reason=None,
    )


def _default_runtime_status() -> Dict[str, Any]:
    return build_runtime_status()


def _coerce_positive_float(raw: str | None, default: float) -> float:
    if raw in (None, ""):
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


_DEFAULT_ALLOWED_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
)


def _parse_allowed_origins(raw: str | None) -> List[str]:
    if raw in (None, ""):
        return list(_DEFAULT_ALLOWED_ORIGINS)
    origins = []
    for item in raw.split(","):
        origin = item.strip().rstrip("/")
        if origin:
            origins.append(origin)
    return origins or list(_DEFAULT_ALLOWED_ORIGINS)


def _normalize_origin(raw: str | None) -> str | None:
    if raw in (None, ""):
        return None
    return str(raw).strip().rstrip("/")


_ALLOWED_ORIGINS = _parse_allowed_origins(os.getenv("APP_ALLOWED_ORIGINS"))
_ALLOWED_ORIGIN_SET = set(_ALLOWED_ORIGINS)


def _mapping_get(mapping: Any, key: str) -> str | None:
    if mapping is None:
        return None
    getter = getattr(mapping, "get", None)
    if callable(getter):
        value = getter(key)
        if value not in (None, ""):
            return str(value)
        value = getter(key.lower())
        if value not in (None, ""):
            return str(value)
    items = getattr(mapping, "items", None)
    if not callable(items):
        return None
    for candidate, value in items():
        if str(candidate).lower() == key.lower() and value not in (None, ""):
            return str(value)
    return None


def _extract_host(raw: str | None) -> str | None:
    if raw in (None, ""):
        return None
    host = str(raw).strip()
    if "," in host:
        host = host.split(",", 1)[0].strip()
    if host.startswith("[") and "]" in host:
        return host[1 : host.index("]")].lower()
    if host.count(":") == 1:
        host = host.split(":", 1)[0]
    return host.lower()


def _is_loopback_host(raw: str | None) -> bool:
    return _extract_host(raw) in {"127.0.0.1", "::1", "localhost", "testclient"}


def _origin_is_allowed(origin: str | None) -> bool:
    normalized = _normalize_origin(origin)
    if normalized is None:
        return True
    return "*" in _ALLOWED_ORIGIN_SET or normalized in _ALLOWED_ORIGIN_SET


def _configured_api_token() -> str | None:
    token = os.getenv("APP_API_TOKEN", "").strip()
    return token or None


def _extract_bearer_token(raw: str | None) -> str | None:
    if raw in (None, ""):
        return None
    parts = str(raw).strip().split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


def _extract_supplied_token(headers: Any, query_params: Any = None) -> str | None:
    bearer = _extract_bearer_token(_mapping_get(headers, "authorization"))
    if bearer:
        return bearer
    header_token = _mapping_get(headers, "x-sim-token")
    if header_token:
        return header_token
    return _mapping_get(query_params, "token")


def _request_client_host(request: Request) -> str | None:
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    if host not in (None, ""):
        return str(host)
    return _extract_host(_mapping_get(getattr(request, "headers", None), "x-forwarded-for"))


def _websocket_client_host(ws: WebSocket) -> str | None:
    client = getattr(ws, "client", None)
    host = getattr(client, "host", None)
    if host not in (None, ""):
        return str(host)
    return _extract_host(_mapping_get(getattr(ws, "headers", None), "x-forwarded-for"))


def _http_auth_error(request: Request) -> tuple[int, str] | None:
    headers = getattr(request, "headers", None)
    origin = _mapping_get(headers, "origin")
    if not _origin_is_allowed(origin):
        return 403, "Origin not allowed"

    if _is_loopback_host(_request_client_host(request)):
        return None

    expected = _configured_api_token()
    if expected is None:
        return 503, "Remote access disabled until APP_API_TOKEN is configured"

    supplied = _extract_supplied_token(headers)
    if supplied != expected:
        return 401, "Invalid or missing API token"
    return None


def _authorize_http_request(request: Request) -> None:
    error = _http_auth_error(request)
    if error is None:
        return
    status_code, detail = error
    raise HTTPException(status_code=status_code, detail=detail)


def _websocket_auth_error(ws: WebSocket) -> tuple[int, str] | None:
    headers = getattr(ws, "headers", None)
    origin = _mapping_get(headers, "origin")
    if not _origin_is_allowed(origin):
        return 4403, "Origin not allowed"

    if _is_loopback_host(_websocket_client_host(ws)):
        return None

    expected = _configured_api_token()
    if expected is None:
        return 4403, "Remote access disabled until APP_API_TOKEN is configured"

    supplied = _extract_supplied_token(headers, getattr(ws, "query_params", None))
    if supplied != expected:
        return 4401, "Invalid or missing API token"
    return None


async def _reject_websocket(ws: WebSocket, *, code: int, reason: str) -> None:
    try:
        await ws.close(code=code, reason=reason)
    except TypeError:
        await ws.close(code=code)
    except Exception:
        logger.debug(
            "Failed to close unauthorized websocket cleanly",
            exc_info=True,
        )


def _collect_recent_news(news_generator: Any, symbols: List[str]) -> List[Dict[str, Any]]:
    news_items: List[Dict[str, Any]] = []
    if not getattr(news_generator, "news_history", None):
        return news_items

    last_news = (
        news_generator.news_history[-len(symbols):]
        if len(news_generator.news_history) >= len(symbols)
        else news_generator.news_history[-1:]
    )
    for news in last_news:
        news_items.append(
            {
                "symbol": news.get("symbol", ""),
                "news": news.get("news", ""),
                "step": news.get("step", 0),
                "change_pct": news.get("change_pct", 0.0),
            }
        )
    return news_items


def _append_trace_history(
    trace_history: List[Dict[str, Any]],
    current_traces: List[Dict[str, Any]],
    *,
    limit: int = 60,
) -> List[Dict[str, Any]]:
    history = list(trace_history)
    seen = {
        (
            item.get("agent_id"),
            item.get("trace_step"),
            item.get("final_action"),
            item.get("final_response"),
        )
        for item in history
    }
    for trace in current_traces:
        key = (
            trace.get("agent_id"),
            trace.get("trace_step"),
            trace.get("final_action"),
            trace.get("final_response"),
        )
        if key in seen:
            continue
        history.append(trace)
        seen.add(key)
    return history[-limit:]


def _state_payload() -> Dict[str, Any]:
    return {
        "type": "tick",
        "step": state.step,
        "prices": state.prices,
        "spreads": state.spreads,
        "trades": state.trades[-20:],
        "agent_values": state.agent_values,
        "news": state.news,
        "agent_traces": state.agent_traces,
        "advisor_cards": state.advisor_cards,
        "advisor_history": state.advisor_history,
        "llm_status": state.llm_status,
        "runtime_status": state.runtime_status,
    }


def _state_event_payload(event_type: str, **extra: Any) -> Dict[str, Any]:
    with state._lock:
        payload = {
            "type": event_type,
            "step": state.step,
            "prices": state.prices,
            "spreads": state.spreads,
            "trades": state.trades[-20:],
            "agent_values": state.agent_values,
            "news": state.news,
            "agent_traces": state.agent_traces,
            "advisor_cards": state.advisor_cards,
            "advisor_history": state.advisor_history,
            "llm_status": state.llm_status,
            "runtime_status": state.runtime_status,
        }
    payload.update(extra)
    return payload


def _should_broadcast_tick(
    *,
    now_s: float,
    last_broadcast_s: float | None,
    interval_s: float,
    tick_step: int,
    total_steps: int,
) -> bool:
    if tick_step <= 1 or tick_step >= total_steps:
        return True
    if last_broadcast_s is None:
        return True
    return (now_s - last_broadcast_s) >= interval_s


def _append_advisor_history(
    advisor_history: List[Dict[str, Any]],
    current_cards: List[Dict[str, Any]],
    *,
    limit: int = 120,
) -> List[Dict[str, Any]]:
    history = list(advisor_history)
    seen = {
        (
            card.get("symbol"),
            card.get("updated_step"),
            card.get("action"),
            card.get("current_price"),
        )
        for card in history
    }
    for card in current_cards:
        key = (
            card.get("symbol"),
            card.get("updated_step"),
            card.get("action"),
            card.get("current_price"),
        )
        if key in seen:
            continue
        history.append(dict(card))
        seen.add(key)
    return history[-limit:]


# ---------- Pydantic Models ----------
class StartRequest(BaseModel):
    symbols: List[str] = Field(default_factory=lambda: ["AAPL", "TSLA", "SPY"])
    steps: int = Field(default=1000, ge=1)
    initial_cash: float = Field(default=100000.0, gt=0)
    enable_llm_agents: bool = False
    enable_news_agent: bool = True
    enable_risk_agent: bool = False
    enable_evaluator_agent: bool = False
    enable_advisor_agent: bool = True
    llm_allow_live_trading: bool = True
    llm_max_tool_calls: int = Field(default=5, ge=1, le=10)


# ---------- FastAPI App ----------
app = FastAPI(title="MultiAgent Exchange Dashboard API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Sim-Token"],
)


# ---------- 全局状态 ----------
class SimState:
    def __init__(self):
        self.active = False
        self.paused = False
        self.step = 0
        self.prices: Dict[str, float] = {}
        self.spreads: Dict[str, float] = {}
        self.trades: List[Dict[str, Any]] = []
        self.agent_values: Dict[str, float] = {}
        self.news: List[Dict[str, Any]] = []
        self.agent_traces: List[Dict[str, Any]] = []
        self.advisor_cards: List[Dict[str, Any]] = []
        self.advisor_history: List[Dict[str, Any]] = []
        self.llm_status: Dict[str, Any] = _default_llm_status()
        self.runtime_status: Dict[str, Any] = _default_runtime_status()
        self._lock = threading.Lock()

    def reset(self):
        with self._lock:
            self.active = False
            self.paused = False
            self.step = 0
            self.prices = {}
            self.spreads = {}
            self.trades = []
            self.agent_values = {}
            self.news = []
            self.agent_traces = []
            self.advisor_cards = []
            self.advisor_history = []
            self.llm_status = _default_llm_status()
            self.runtime_status = _default_runtime_status()


state = SimState()


# ---------- WebSocket 管理 ----------
@dataclass(slots=True)
class ManagedConnection:
    websocket: WebSocket
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ConnectionManager:
    def __init__(self):
        self.connections: List[ManagedConnection] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_lock = threading.Lock()
        self._queue_lock = threading.Lock()
        self._pending_tick: Dict[str, Any] | None = None
        self._pending_priority: Deque[Dict[str, Any]] = deque()
        self._drain_future: Future | None = None
        self._send_timeout_s = _coerce_positive_float(
            os.getenv("APP_WS_SEND_TIMEOUT_S"), 1.0
        )

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._loop_lock:
            self._loop = loop

    def get_loop(self) -> asyncio.AbstractEventLoop | None:
        with self._loop_lock:
            return self._loop

    def _find_connection(self, ws: WebSocket) -> ManagedConnection | None:
        for conn in self.connections:
            if conn.websocket is ws:
                return conn
        return None

    async def connect(self, ws: WebSocket) -> ManagedConnection:
        await ws.accept()
        conn = ManagedConnection(websocket=ws)
        self.connections.append(conn)
        logger.info("WebSocket connected: total_connections=%s", len(self.connections))
        return conn

    def disconnect(self, ws: WebSocket):
        conn = self._find_connection(ws)
        if conn is None:
            return
        self.connections.remove(conn)
        logger.info("WebSocket disconnected: total_connections=%s", len(self.connections))

    async def _send_json(self, conn: ManagedConnection, msg: dict):
        async with conn.send_lock:
            await asyncio.wait_for(
                conn.websocket.send_json(msg),
                timeout=self._send_timeout_s,
            )

    async def _send_text(self, conn: ManagedConnection, text: str):
        async with conn.send_lock:
            await asyncio.wait_for(
                conn.websocket.send_text(text),
                timeout=self._send_timeout_s,
            )

    async def send_json(self, ws: WebSocket, msg: dict) -> bool:
        conn = self._find_connection(ws)
        if conn is None:
            return False
        try:
            await self._send_json(conn, msg)
            return True
        except Exception as exc:
            self.disconnect(ws)
            logger.warning(
                "WebSocket direct send failed: message_type=%s step=%s remaining_connections=%s error=%s",
                msg.get("type"),
                msg.get("step"),
                len(self.connections),
                exc,
            )
            return False

    async def send_text(self, ws: WebSocket, text: str) -> bool:
        conn = self._find_connection(ws)
        if conn is None:
            return False
        try:
            await self._send_text(conn, text)
            return True
        except Exception as exc:
            self.disconnect(ws)
            logger.warning(
                "WebSocket text send failed: text=%s remaining_connections=%s error=%s",
                text,
                len(self.connections),
                exc,
            )
            return False

    async def broadcast(self, msg: dict):
        for conn in self.connections[:]:
            try:
                await self._send_json(conn, msg)
            except Exception as exc:
                self.disconnect(conn.websocket)
                logger.warning(
                    "WebSocket broadcast failed: message_type=%s step=%s remaining_connections=%s error=%s",
                    msg.get("type"),
                    msg.get("step"),
                    len(self.connections),
                    exc,
                )

    async def _drain_broadcast_queue(self):
        while True:
            with self._queue_lock:
                if self._pending_priority:
                    msg = self._pending_priority.popleft()
                elif self._pending_tick is not None:
                    msg = self._pending_tick
                    self._pending_tick = None
                else:
                    return
            await self.broadcast(msg)

    def broadcast_threadsafe(self, msg: dict) -> Future | None:
        loop = self.get_loop()
        if loop is None or loop.is_closed():
            logger.warning(
                "WebSocket broadcast skipped: message_type=%s step=%s reason=event_loop_unavailable",
                msg.get("type"),
                msg.get("step"),
            )
            return None

        should_schedule = False
        with self._queue_lock:
            if msg.get("type") == "tick":
                self._pending_tick = msg
            else:
                if msg.get("type") in {"done", "error"}:
                    self._pending_tick = None
                self._pending_priority.append(msg)

            if self._drain_future is None or self._drain_future.done():
                should_schedule = True

        if should_schedule:
            future = asyncio.run_coroutine_threadsafe(
                self._drain_broadcast_queue(), loop
            )
            with self._queue_lock:
                self._drain_future = future
            return future

        with self._queue_lock:
            return self._drain_future


manager = ConnectionManager()


def _dispatch_websocket_message(
    msg: Dict[str, Any],
    *,
    wait: bool = False,
    timeout_s: float = 1.0,
) -> None:
    future = manager.broadcast_threadsafe(msg)
    if future is None or not wait:
        return

    try:
        future.result(timeout=timeout_s)
    except FutureTimeoutError:
        logger.warning(
            "WebSocket broadcast timed out: message_type=%s step=%s timeout_s=%.2f",
            msg.get("type"),
            msg.get("step"),
            timeout_s,
        )
    except Exception as exc:
        logger.warning(
            "WebSocket broadcast scheduling failed: message_type=%s step=%s error=%s",
            msg.get("type"),
            msg.get("step"),
            exc,
        )


# ---------- 仿真线程 ----------
def run_simulation(
    symbols: List[str],
    steps: int,
    initial_cash: float,
    start_config: LLMStartConfig,
    initial_llm_status: Dict[str, Any],
):
    """
    在独立线程中运行仿真，完成后通知主线程。
    """
    from src import Exchange, Simulation
    from src.agents.ReActAgents import (
        AdvisorAgent,
        EvaluatorAgent,
        NewsAgent,
        RiskAgent,
        StrategyAgent,
    )
    from src.agents.SimpleAgents import MarketMakerAgent, MomentumAgent
    from src.agents.llm_factory import (
        LLMConfig,
        get_llm_client_max_retries,
        get_llm_invoke_max_retries,
        get_llm_request_timeout,
    )
    from src.agents.tool.create_tools import create_all_tools
    from src.data import DataFeed, DataLoader
    from src.data.NewsGenerator import NewsGenerator
    from src.environment.event_hub import EV_TRADE, EventHub

    llm_status = dict(initial_llm_status)
    trace_history: List[Dict[str, Any]] = []
    advisor_history: List[Dict[str, Any]] = []
    pause_logged = False
    last_tick_broadcast_at: float | None = None
    runtime_tracker = RuntimeStatusTracker(total_steps=steps)
    heartbeat_interval_s = _coerce_positive_float(
        os.getenv("APP_RUNTIME_HEARTBEAT_INTERVAL_S"), 10.0
    )
    stall_warning_s = _coerce_positive_float(
        os.getenv("APP_RUNTIME_STALL_WARNING_S"), 30.0
    )
    tick_broadcast_interval_s = _coerce_positive_float(
        os.getenv("APP_WS_TICK_INTERVAL_S"), 0.25
    )
    heartbeat_stop = threading.Event()

    def sync_runtime_status(*, heartbeat: bool = False) -> Dict[str, Any]:
        snapshot = runtime_tracker.heartbeat() if heartbeat else runtime_tracker.snapshot()
        with state._lock:
            state.runtime_status = dict(snapshot)
        return snapshot

    def log_runtime_heartbeat(snapshot: Dict[str, Any]) -> None:
        phase_elapsed_s = float(snapshot.get("phase_elapsed_s") or 0.0)
        should_warn = (
            snapshot.get("stage") not in {"idle", "paused", "completed", "error"}
            and phase_elapsed_s >= stall_warning_s
        )
        log_fn = logger.warning if should_warn else logger.info
        prefix = "Runtime heartbeat stalled" if should_warn else "Runtime heartbeat"
        log_fn("%s: %s", prefix, format_runtime_status(snapshot))

    def runtime_watchdog_loop() -> None:
        while not heartbeat_stop.wait(heartbeat_interval_s):
            log_runtime_heartbeat(sync_runtime_status(heartbeat=True))

    def on_simulation_runtime_event(event: Dict[str, Any]) -> None:
        event_name = str(event.get("event") or "")
        step = int(event.get("step") or 0)
        if event_name == "simulation_step_started":
            runtime_tracker.update(
                state="running",
                stage="step",
                current_step=step,
                completed_step=max(0, step - 1),
                agent_id=None,
                agent_type=None,
                llm_phase=None,
                provider=None,
                model_name=None,
                message="simulation_step_started",
                last_event=event_name,
                details={
                    "exchange_time": event.get("exchange_time"),
                    "agent_count": event.get("agent_count"),
                },
            )
        elif event_name == "agent_step_started":
            runtime_tracker.update(
                state="running",
                stage="agent",
                current_step=step,
                agent_id=event.get("agent_id"),
                agent_type=event.get("agent_type"),
                llm_phase=None,
                provider=None,
                model_name=None,
                message="agent_step_started",
                last_event=event_name,
                details={},
            )
        elif event_name == "agent_step_finished":
            runtime_tracker.update(
                state="running",
                stage="step",
                current_step=step,
                agent_id=None,
                agent_type=None,
                llm_phase=None,
                provider=None,
                model_name=None,
                message="agent_step_finished",
                last_event=event_name,
                details={
                    "finished_agent_id": event.get("agent_id"),
                    "finished_agent_type": event.get("agent_type"),
                    "elapsed_s": event.get("elapsed_s"),
                },
            )
        elif event_name == "agent_step_failed":
            runtime_tracker.update(
                state="running",
                stage="agent",
                current_step=step,
                agent_id=event.get("agent_id"),
                agent_type=event.get("agent_type"),
                llm_phase=None,
                provider=None,
                model_name=None,
                message="agent_step_failed",
                last_event=event_name,
                details={"error": event.get("error")},
            )
        elif event_name == "simulation_step_finished":
            runtime_tracker.update(
                state="running",
                stage="step",
                current_step=step,
                completed_step=step,
                agent_id=None,
                agent_type=None,
                llm_phase=None,
                provider=None,
                model_name=None,
                message="simulation_step_finished",
                last_event=event_name,
                details={
                    "elapsed_s": event.get("elapsed_s"),
                    "advanced": event.get("advanced"),
                    "price_count": event.get("price_count"),
                },
            )
        if event_name:
            sync_runtime_status()

    def on_llm_runtime_event(event: Dict[str, Any]) -> None:
        event_name = str(event.get("event") or "")
        step = int(event.get("step") or 0)
        if event_name == "llm_started":
            runtime_tracker.update(
                state="running",
                stage="llm",
                current_step=step,
                agent_id=event.get("agent_id"),
                agent_type=event.get("agent_type"),
                llm_phase=event.get("phase"),
                provider=event.get("provider"),
                model_name=event.get("model_name"),
                message="llm_invoke_started",
                last_event=event_name,
                details={"messages": event.get("messages")},
            )
        elif event_name == "llm_retrying":
            runtime_tracker.update(
                state="running",
                stage="llm",
                current_step=step,
                agent_id=event.get("agent_id"),
                agent_type=event.get("agent_type"),
                llm_phase=event.get("phase"),
                provider=event.get("provider"),
                model_name=event.get("model_name"),
                message="llm_invoke_retrying",
                last_event=event_name,
                details={
                    "attempt": event.get("attempt"),
                    "max_attempts": event.get("max_attempts"),
                    "retry_in_s": event.get("retry_in_s"),
                    "error": event.get("error"),
                },
            )
        elif event_name == "llm_finished":
            runtime_tracker.update(
                state="running",
                stage="agent",
                current_step=step,
                agent_id=event.get("agent_id"),
                agent_type=event.get("agent_type"),
                llm_phase=None,
                provider=event.get("provider"),
                model_name=event.get("model_name"),
                message="llm_invoke_finished",
                last_event=event_name,
                details={
                    "phase": event.get("phase"),
                    "elapsed_s": event.get("elapsed_s"),
                    "tool_calls": event.get("tool_calls"),
                    "content_chars": event.get("content_chars"),
                },
            )
        elif event_name == "llm_failed":
            runtime_tracker.update(
                state="running",
                stage="agent",
                current_step=step,
                agent_id=event.get("agent_id"),
                agent_type=event.get("agent_type"),
                llm_phase=None,
                provider=event.get("provider"),
                model_name=event.get("model_name"),
                message="llm_invoke_failed",
                last_event=event_name,
                details={
                    "phase": event.get("phase"),
                    "elapsed_s": event.get("elapsed_s"),
                    "error": event.get("error"),
                },
            )
        if event_name:
            sync_runtime_status()

    def run_auxiliary_agent_step(agent: Any, *, step: int) -> None:
        agent_id = getattr(agent, "agent_id", getattr(agent, "agentId", "unknown"))
        agent_type = agent.__class__.__name__
        runtime_tracker.update(
            state="running",
            stage="agent",
            current_step=step,
            agent_id=agent_id,
            agent_type=agent_type,
            llm_phase=None,
            provider=None,
            model_name=None,
            message="agent_step_started",
            last_event="agent_step_started",
            details={"source": "auxiliary"},
        )
        sync_runtime_status()
        logger.info("Auxiliary agent step started: step=%s agent=%s type=%s", step, agent_id, agent_type)
        started_at = time.perf_counter()
        try:
            agent.step()
        except Exception as exc:
            runtime_tracker.update(
                state="running",
                stage="agent",
                current_step=step,
                agent_id=agent_id,
                agent_type=agent_type,
                llm_phase=None,
                provider=None,
                model_name=None,
                message="agent_step_failed",
                last_event="agent_step_failed",
                details={"source": "auxiliary", "error": str(exc)},
            )
            sync_runtime_status()
            logger.exception(
                "Auxiliary agent step failed: step=%s agent=%s type=%s error=%s",
                step,
                agent_id,
                agent_type,
                exc,
            )
            return

        elapsed_s = round(time.perf_counter() - started_at, 3)
        runtime_tracker.update(
            state="running",
            stage="step",
            current_step=step,
            agent_id=None,
            agent_type=None,
            llm_phase=None,
            provider=None,
            model_name=None,
            message="agent_step_finished",
            last_event="agent_step_finished",
            details={
                "source": "auxiliary",
                "finished_agent_id": agent_id,
                "finished_agent_type": agent_type,
                "elapsed_s": elapsed_s,
            },
        )
        sync_runtime_status()
        logger.info(
            "Auxiliary agent step finished: step=%s agent=%s type=%s elapsed_s=%.3f",
            step,
            agent_id,
            agent_type,
            elapsed_s,
        )

    runtime_tracker.update(
        state="running",
        stage="bootstrapping",
        current_step=0,
        completed_step=0,
        message="simulation_bootstrap_started",
        last_event="simulation_thread_started",
        details={
            "symbols": list(symbols),
            "steps": steps,
            "initial_cash": initial_cash,
        },
    )
    sync_runtime_status()
    threading.Thread(target=runtime_watchdog_loop, daemon=True).start()

    logger.info(
        "Simulation thread started: symbols=%s steps=%s initial_cash=%.2f llm_enabled=%s advisor_enabled=%s",
        symbols,
        steps,
        initial_cash,
        start_config.enable_llm_agents,
        start_config.enable_advisor_agent,
    )

    try:
        hub = EventHub()
        exchange = Exchange(initial_cash=initial_cash, hub=hub)
        news_gen = NewsGenerator(hub=hub, symbols=symbols)

        sim = Simulation(
            exchange=exchange,
            symbols=symbols,
            initial_cash=initial_cash,
            hub=hub,
            async_mode=False,
            news_generator=news_gen,
            runtime_status_callback=on_simulation_runtime_event,
        )

        loader = DataLoader()
        sim.data_feed = DataFeed(exchange, symbols, loader)

        recent_trades: List[Dict[str, Any]] = []
        trace_agents: List[Any] = []
        advisor_agents: List[Any] = []
        background_agents: List[Any] = []
        advisor_context: Dict[str, List[Dict[str, Any]]] = {"traces": []}

        def on_trade(msg):
            payload = msg.get("payload") or {}
            recent_trades.append(
                {
                    "symbol": payload.get("symbol", ""),
                    "side": payload.get("side", ""),
                    "price": payload.get("price", 0),
                    "quantity": payload.get("quantity", 0),
                    "step": state.step,
                }
            )
            if len(recent_trades) > 20:
                recent_trades.pop(0)

        hub.on(EV_TRADE, on_trade)

        mm = MarketMakerAgent(
            agent_id="mm-1",
            exchange=exchange,
            symbols=symbols,
            spread_bps=12.0,
            order_size=8,
            target_position=50,
        )
        sim.register_agent(mm, agentId="mm-1")
        for symbol in symbols:
            exchange.position_records["mm-1"][symbol] = 50

        mom = MomentumAgent(
            agent_id="mom-1",
            exchange=exchange,
            symbols=symbols,
            lookback_period=3,
            momentum_threshold=0.005,
            order_size=12,
        )
        sim.register_agent(mom, agentId="mom-1")
        for symbol in symbols:
            exchange.position_records["mom-1"][symbol] = 30

        if start_config.enable_risk_agent:
            risk_agent = RiskAgent(
                agent_id="risk-agent-1",
                exchange=exchange,
                symbols=symbols,
                tools=[],
                hub=hub,
            )
            # RiskAgent 在 __init__ 里注册 pre-trade risk policy，
            # 同时作为后台观察者输出审计 trace。
            background_agents.append(risk_agent)
            trace_agents.append(risk_agent)

        if start_config.enable_advisor_agent:
            advisor_agent = AdvisorAgent(
                agent_id="advisor-agent-1",
                exchange=exchange,
                symbols=symbols,
                news_generator=news_gen,
                trace_provider=lambda: list(advisor_context["traces"]),
            )
            advisor_agents.append(advisor_agent)

        if start_config.enable_llm_agents:
            llm_config = LLMConfig.from_env()
            try:
                strategy_tools = filter_live_trading_tools(
                    create_all_tools(
                        exchange=exchange,
                        news_generator=news_gen,
                        memory_store=None,
                        agent_id="strategy-agent-1",
                    ),
                    allow_live_trading=start_config.llm_allow_live_trading,
                )
                strategy_agent = StrategyAgent(
                    agent_id="strategy-agent-1",
                    exchange=exchange,
                    symbols=symbols,
                    tools=strategy_tools,
                    llm_config=llm_config,
                    max_tool_calls=start_config.llm_max_tool_calls,
                    allow_live_trading=start_config.llm_allow_live_trading,
                    runtime_status_callback=on_llm_runtime_event,
                )
                sim.register_agent(strategy_agent, agentId="strategy-agent-1")
                trace_agents.append(strategy_agent)

                if start_config.enable_news_agent:
                    news_agent = NewsAgent(
                        agent_id="news-agent-1",
                        exchange=exchange,
                        symbols=symbols,
                        tools=create_all_tools(
                            exchange=exchange,
                            news_generator=news_gen,
                            memory_store=None,
                            agent_id="news-agent-1",
                        ),
                        news_generator=news_gen,
                        llm_config=llm_config,
                        max_tool_calls=start_config.llm_max_tool_calls,
                        runtime_status_callback=on_llm_runtime_event,
                    )
                    sim.register_agent(news_agent, agentId="news-agent-1")
                    trace_agents.append(news_agent)

                if start_config.enable_evaluator_agent:
                    evaluator_agent = EvaluatorAgent(
                        agent_id="evaluator-agent-1",
                        exchange=exchange,
                        symbols=symbols,
                        tools=create_all_tools(
                            exchange=exchange,
                            news_generator=news_gen,
                            memory_store=None,
                            agent_id="evaluator-agent-1",
                        ),
                        llm_config=llm_config,
                        max_tool_calls=start_config.llm_max_tool_calls,
                        runtime_status_callback=on_llm_runtime_event,
                    )
                    sim.register_agent(evaluator_agent, agentId="evaluator-agent-1")
                    trace_agents.append(evaluator_agent)

                llm_status = build_llm_status(
                    requested=True,
                    configured=True,
                    enabled=True,
                    provider=llm_config.provider,
                    model_name=llm_config.model_name,
                    reason=None,
                )
                logger.info(
                    "LLM agents bootstrapped: provider=%s model=%s allow_live_trading=%s max_tool_calls=%s timeout_s=%.1f invoke_max_retries=%s client_max_retries=%s",
                    llm_config.provider,
                    llm_config.model_name,
                    start_config.llm_allow_live_trading,
                    start_config.llm_max_tool_calls,
                    get_llm_request_timeout(),
                    get_llm_invoke_max_retries(),
                    get_llm_client_max_retries(),
                )
            except Exception as exc:
                llm_status["enabled"] = False
                llm_status["reason"] = f"llm_bootstrap_error:{exc}"
                logger.exception("LLM bootstrap failed: error=%s", exc)

        runtime_tracker.update(
            state="running",
            stage="step",
            current_step=0,
            completed_step=0,
            message="simulation_bootstrap_finished",
            last_event="simulation_bootstrap_finished",
            details={
                "llm_enabled": llm_status.get("enabled", False),
                "trace_agents": len(trace_agents),
                "advisor_agents": len(advisor_agents),
                "background_agents": len(background_agents),
            },
        )
        sync_runtime_status()

        for i in range(steps):
            while state.paused:
                if not pause_logged:
                    runtime_tracker.update(
                        state="paused",
                        stage="paused",
                        current_step=i + 1,
                        completed_step=state.step,
                        agent_id=None,
                        agent_type=None,
                        llm_phase=None,
                        provider=None,
                        model_name=None,
                        message="simulation_paused",
                        last_event="simulation_paused",
                        details={"requested_step": i + 1},
                    )
                    sync_runtime_status()
                    logger.info(
                        "Simulation paused: requested_step=%s completed_step=%s",
                        i + 1,
                        state.step,
                    )
                    pause_logged = True
                time.sleep(0.1)
            if pause_logged:
                runtime_tracker.update(
                    state="running",
                    stage="step",
                    current_step=i + 1,
                    completed_step=state.step,
                    agent_id=None,
                    agent_type=None,
                    llm_phase=None,
                    provider=None,
                    model_name=None,
                    message="simulation_resumed",
                    last_event="simulation_resumed",
                    details={"requested_step": i + 1},
                )
                sync_runtime_status()
                logger.info(
                    "Simulation resumed: requested_step=%s completed_step=%s",
                    i + 1,
                    state.step,
                )
                pause_logged = False

            st = sim.step()
            for agent in background_agents:
                run_auxiliary_agent_step(agent, step=i + 1)

            prices = st.get("prices", {})
            spreads = st.get("spreads", {})
            agent_values = st.get("agent_values", {})
            news_items = _collect_recent_news(news_gen, symbols)

            base_traces = extract_agent_traces(trace_agents, current_step=i + 1)
            advisor_context["traces"] = list(trace_history[-12:]) + list(base_traces)
            for advisor_agent in advisor_agents:
                run_auxiliary_agent_step(advisor_agent, step=i + 1)
            advisor_traces = extract_agent_traces(advisor_agents, current_step=i + 1)
            current_traces = list(base_traces) + list(advisor_traces)
            advisor_cards = extract_advisor_cards(advisor_agents)
            advisor_history = _append_advisor_history(advisor_history, advisor_cards)
            trace_history = _append_trace_history(trace_history, current_traces)
            llm_status = apply_trace_runtime_status(llm_status, trace_history)
            runtime_tracker.update(
                state="running",
                stage="step",
                current_step=i + 1,
                completed_step=i + 1,
                agent_id=None,
                agent_type=None,
                llm_phase=None,
                provider=None,
                model_name=None,
                message="tick_ready",
                last_event="tick_ready",
                details={
                    "trace_count": len(trace_history),
                    "advisor_card_count": len(advisor_cards),
                },
            )
            runtime_status = sync_runtime_status()

            tick = build_tick_payload(
                step=i + 1,
                prices=prices,
                spreads=spreads,
                trades=list(recent_trades[-20:]),
                agent_values=agent_values,
                news=news_items,
                agent_traces=list(trace_history),
                advisor_cards=advisor_cards,
                advisor_history=list(advisor_history),
                llm_status=llm_status,
                runtime_status=runtime_status,
            )

            with state._lock:
                state.step = i + 1
                state.prices = prices
                state.spreads = spreads
                state.trades = list(recent_trades[-20:])
                state.agent_values = agent_values
                state.news = news_items
                state.agent_traces = list(trace_history)
                state.advisor_cards = list(advisor_cards)
                state.advisor_history = list(advisor_history)
                state.llm_status = dict(llm_status)
                state.runtime_status = dict(runtime_status)

            now_s = time.perf_counter()
            if _should_broadcast_tick(
                now_s=now_s,
                last_broadcast_s=last_tick_broadcast_at,
                interval_s=tick_broadcast_interval_s,
                tick_step=i + 1,
                total_steps=steps,
            ):
                _dispatch_websocket_message(tick)
                last_tick_broadcast_at = now_s
            time.sleep(0.05)
    except Exception as exc:
        runtime_status = runtime_tracker.update(
            state="error",
            stage="error",
            current_step=state.step,
            completed_step=state.step,
            message="simulation_thread_failed",
            last_event="simulation_thread_failed",
            details={"error": str(exc)},
        )
        with state._lock:
            state.runtime_status = dict(runtime_status)
        logger.exception(
            "Simulation thread failed: completed_step=%s error=%s",
            state.step,
            exc,
        )
        with state._lock:
            state.active = False
            state.llm_status = {
                **state.llm_status,
                "reason": f"simulation_error:{exc}",
            }
        _dispatch_websocket_message(
            _state_event_payload("error", message=str(exc)),
            wait=True,
        )
        heartbeat_stop.set()
        return

    with state._lock:
        state.active = False
        state.runtime_status = runtime_tracker.update(
            state="completed",
            stage="completed",
            current_step=state.step,
            completed_step=state.step,
            agent_id=None,
            agent_type=None,
            llm_phase=None,
            provider=None,
            model_name=None,
            message="simulation_completed",
            last_event="simulation_completed",
            details={},
        )

    logger.info("Simulation thread completed: completed_step=%s", state.step)
    _dispatch_websocket_message(
        _state_event_payload("done"),
        wait=True,
    )
    heartbeat_stop.set()


# ---------- REST API ----------
@app.on_event("startup")
async def startup_event() -> None:
    manager.set_loop(asyncio.get_running_loop())


@app.post("/api/start")
async def start_simulation(req: StartRequest, request: Request):
    from src.agents.llm_factory import LLMConfig

    _authorize_http_request(request)

    if state.active:
        raise HTTPException(status_code=400, detail="Simulation already running")

    start_config = LLMStartConfig.from_request(req)
    llm_config = LLMConfig.from_env()
    llm_status = build_llm_status(
        requested=start_config.enable_llm_agents,
        configured=llm_config.is_configured(),
        enabled=False,
        provider=llm_config.provider,
        model_name=llm_config.model_name,
        reason=None,
    )
    if start_config.enable_llm_agents and not llm_status["configured"]:
        llm_status["reason"] = "llm_not_configured"

    logger.info(
        "Start request received: symbols=%s steps=%s initial_cash=%.2f llm_enabled=%s news_agent=%s risk_agent=%s evaluator_agent=%s advisor_agent=%s",
        req.symbols,
        req.steps,
        req.initial_cash,
        req.enable_llm_agents,
        req.enable_news_agent,
        req.enable_risk_agent,
        req.enable_evaluator_agent,
        req.enable_advisor_agent,
    )

    state.reset()
    with state._lock:
        state.active = True
        state.paused = False
        state.llm_status = dict(llm_status)
        state.runtime_status = build_runtime_status(
            state="running",
            stage="bootstrapping",
            total_steps=req.steps,
            current_step=0,
            completed_step=0,
            message="start_request_accepted",
            last_event="start_request_accepted",
            details={"symbols": list(req.symbols)},
        )

    thread = threading.Thread(
        target=run_simulation,
        args=(req.symbols, req.steps, req.initial_cash, start_config, llm_status),
        daemon=True,
    )
    thread.start()
    return {
        "status": "started",
        "steps": req.steps,
        "llm_status": llm_status,
        "runtime_status": dict(state.runtime_status),
    }


@app.post("/api/pause")
async def pause_simulation(request: Request):
    _authorize_http_request(request)
    if not state.active:
        raise HTTPException(status_code=400, detail="No active simulation")
    state.paused = True
    logger.info("Pause request received: current_step=%s", state.step)
    return {"status": "paused"}


@app.post("/api/resume")
async def resume_simulation(request: Request):
    _authorize_http_request(request)
    if not state.active:
        raise HTTPException(status_code=400, detail="No active simulation")
    state.paused = False
    logger.info("Resume request received: current_step=%s", state.step)
    return {"status": "resumed"}


@app.get("/api/status")
async def get_status(request: Request):
    _authorize_http_request(request)
    with state._lock:
        return {
            "active": state.active,
            "paused": state.paused,
            **_state_payload(),
        }


# ---------- WebSocket ----------
@app.websocket("/ws/sim")
async def websocket_endpoint(ws: WebSocket):
    auth_error = _websocket_auth_error(ws)
    if auth_error is not None:
        code, reason = auth_error
        logger.warning(
            "Rejected websocket connection: client=%s reason=%s",
            _websocket_client_host(ws),
            reason,
        )
        await _reject_websocket(ws, code=code, reason=reason)
        return

    manager.set_loop(asyncio.get_running_loop())
    await manager.connect(ws)
    try:
        with state._lock:
            initial_payload = _state_payload() if state.active else None
        if initial_payload is not None:
            if not await manager.send_json(ws, initial_payload):
                return
        while True:
            data = await ws.receive_text()
            if data == "ping":
                if not await manager.send_text(ws, "pong"):
                    return
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("WebSocket endpoint failed: error=%s", exc)
    finally:
        manager.disconnect(ws)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.server.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        ws_ping_interval=None,
        ws_ping_timeout=None,
    )
