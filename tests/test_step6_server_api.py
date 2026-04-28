from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import patch

from tests._dependency_stubs import install

install()

from src.server import main as server_main


class DummyThread:
    instances = []

    def __init__(self, target, args, daemon):
        self.target = target
        self.args = args
        self.daemon = daemon
        self.started = False
        DummyThread.instances.append(self)

    def start(self) -> None:
        self.started = True


class DummyFuture:
    def __init__(self, *, done: bool = False) -> None:
        self.timeouts = []
        self._done = done

    def result(self, timeout=None):
        self.timeouts.append(timeout)
        return None

    def done(self):
        return self._done


class DummyLoop:
    def is_closed(self) -> bool:
        return False


class DummyClient:
    def __init__(self, host: str = "127.0.0.1") -> None:
        self.host = host


class DummyRequest:
    def __init__(self, host: str = "127.0.0.1", headers=None) -> None:
        self.client = DummyClient(host)
        self.headers = headers or {"origin": "http://localhost:5173"}


class DummyAuthWebSocket:
    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        headers=None,
        query_params=None,
    ) -> None:
        self.client = DummyClient(host)
        self.headers = headers or {"origin": "http://localhost:5173"}
        self.query_params = query_params or {}


class ConcurrentWebSocket:
    def __init__(self) -> None:
        self.accepted = False
        self.sent = []
        self.active_sends = 0
        self.overlap_detected = False

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, payload) -> None:
        await self._record("json", payload)

    async def send_text(self, payload) -> None:
        await self._record("text", payload)

    async def _record(self, kind: str, payload) -> None:
        if self.active_sends > 0:
            self.overlap_detected = True
        self.active_sends += 1
        await asyncio.sleep(0)
        self.sent.append((kind, payload))
        self.active_sends -= 1


class FakeProtocol:
    def __init__(self, config, server_state, app_state, _loop=None):
        self.config = config
        self.server_state = server_state
        self.app_state = app_state
        self.loop = _loop


class Step6ServerApiTests(unittest.TestCase):
    def setUp(self) -> None:
        DummyThread.instances = []
        server_main.state.reset()

    def tearDown(self) -> None:
        server_main.state.reset()

    def test_status_exposes_llm_and_trace_fields(self) -> None:
        with server_main.state._lock:
            server_main.state.active = True
            server_main.state.step = 7
            server_main.state.agent_traces = [{"agent_id": "strategy-agent-1"}]
            server_main.state.advisor_cards = [{"symbol": "AAPL", "action": "观望"}]
            server_main.state.advisor_history = [{"symbol": "AAPL", "updated_step": 7}]
            server_main.state.llm_status = {"requested": True, "enabled": False}
            server_main.state.runtime_status = {
                "state": "running",
                "stage": "llm",
                "current_step": 8,
                "completed_step": 7,
                "agent_id": "news-agent-1",
                "llm_phase": "news_think",
            }

        payload = asyncio.run(server_main.get_status(DummyRequest()))

        self.assertTrue(payload["active"])
        self.assertEqual(payload["step"], 7)
        self.assertEqual(payload["agent_traces"][0]["agent_id"], "strategy-agent-1")
        self.assertEqual(payload["advisor_cards"][0]["symbol"], "AAPL")
        self.assertEqual(payload["advisor_history"][0]["updated_step"], 7)
        self.assertTrue(payload["llm_status"]["requested"])
        self.assertEqual(payload["runtime_status"]["stage"], "llm")
        self.assertEqual(payload["runtime_status"]["agent_id"], "news-agent-1")

    def test_start_simulation_passes_llm_config_to_worker(self) -> None:
        req = server_main.StartRequest(
            steps=5,
            enable_llm_agents=True,
            enable_news_agent=False,
            enable_risk_agent=True,
            enable_advisor_agent=False,
            llm_allow_live_trading=False,
            llm_max_tool_calls=4,
        )

        with patch("src.server.main.threading.Thread", DummyThread):
            response = asyncio.run(server_main.start_simulation(req, DummyRequest()))

        self.assertEqual(len(DummyThread.instances), 1)
        thread = DummyThread.instances[0]
        self.assertTrue(thread.started)
        self.assertIs(thread.target, server_main.run_simulation)
        self.assertEqual(thread.args[0], req.symbols)
        self.assertEqual(thread.args[1], 5)
        self.assertEqual(thread.args[2], req.initial_cash)

        start_config = thread.args[3]
        llm_status = thread.args[4]

        self.assertTrue(start_config.enable_llm_agents)
        self.assertTrue(start_config.enable_risk_agent)
        self.assertFalse(start_config.enable_advisor_agent)
        self.assertFalse(start_config.llm_allow_live_trading)
        self.assertEqual(start_config.llm_max_tool_calls, 4)
        self.assertTrue(response["llm_status"]["requested"])
        self.assertEqual(response["llm_status"], llm_status)
        self.assertEqual(response["runtime_status"]["stage"], "bootstrapping")
        self.assertEqual(response["runtime_status"]["total_steps"], 5)

    def test_connection_manager_uses_configured_event_loop(self) -> None:
        manager = server_main.ConnectionManager()
        loop = DummyLoop()
        manager.set_loop(loop)

        with patch("src.server.main.asyncio.run_coroutine_threadsafe", return_value="ok") as mock_run:
            future = manager.broadcast_threadsafe({"type": "tick", "step": 9})

        self.assertEqual(future, "ok")
        coroutine, scheduled_loop = mock_run.call_args.args
        self.assertIs(scheduled_loop, loop)
        coroutine.close()

    def test_connection_manager_coalesces_tick_broadcasts(self) -> None:
        manager = server_main.ConnectionManager()
        loop = DummyLoop()
        manager.set_loop(loop)
        in_flight = DummyFuture(done=False)

        with patch("src.server.main.asyncio.run_coroutine_threadsafe", return_value=in_flight) as mock_run:
            first = manager.broadcast_threadsafe({"type": "tick", "step": 8})
            second = manager.broadcast_threadsafe({"type": "tick", "step": 9})

        self.assertIs(first, in_flight)
        self.assertIs(second, in_flight)
        self.assertEqual(mock_run.call_count, 1)
        mock_run.call_args.args[0].close()

    def test_done_message_clears_pending_tick_and_schedules_priority_broadcast(self) -> None:
        manager = server_main.ConnectionManager()
        loop = DummyLoop()
        manager.set_loop(loop)
        stale = DummyFuture(done=False)
        fresh = DummyFuture(done=True)

        with patch("src.server.main.asyncio.run_coroutine_threadsafe", side_effect=[stale, fresh]) as mock_run:
            manager.broadcast_threadsafe({"type": "tick", "step": 8})
            stale._done = True
            result = manager.broadcast_threadsafe({"type": "done", "step": 200})

        self.assertIs(result, fresh)
        self.assertEqual(mock_run.call_count, 2)
        for call in mock_run.call_args_list:
            call.args[0].close()

    def test_dispatch_websocket_message_waits_when_requested(self) -> None:
        future = DummyFuture()

        with patch.object(server_main.manager, "broadcast_threadsafe", return_value=future) as mock_broadcast:
            server_main._dispatch_websocket_message({"type": "done", "step": 12}, wait=True, timeout_s=2.5)

        mock_broadcast.assert_called_once_with({"type": "done", "step": 12})
        self.assertEqual(future.timeouts, [2.5])

    def test_connection_manager_serializes_broadcast_and_pong_sends(self) -> None:
        async def scenario() -> ConcurrentWebSocket:
            manager = server_main.ConnectionManager()
            ws = ConcurrentWebSocket()
            await manager.connect(ws)
            await asyncio.gather(
                manager.send_json(ws, {"type": "tick", "step": 8}),
                manager.send_text(ws, "pong"),
            )
            return ws

        ws = asyncio.run(scenario())

        self.assertTrue(ws.accepted)
        self.assertEqual(len(ws.sent), 2)
        self.assertFalse(ws.overlap_detected)

    def test_uvicorn_keepalive_patch_disables_default_ping_values(self) -> None:
        PatchedProtocol = type("PatchedProtocol", (FakeProtocol,), {})
        server_main._patch_uvicorn_protocol_keepalive(PatchedProtocol)

        config = type(
            "Config",
            (),
            {"ws_ping_interval": 20.0, "ws_ping_timeout": 20.0},
        )()
        PatchedProtocol(config, object(), {})

        self.assertIsNone(config.ws_ping_interval)
        self.assertIsNone(config.ws_ping_timeout)

    def test_uvicorn_keepalive_patch_preserves_explicit_custom_values(self) -> None:
        PatchedProtocol = type("PatchedProtocolCustom", (FakeProtocol,), {})
        server_main._patch_uvicorn_protocol_keepalive(PatchedProtocol)

        config = type(
            "Config",
            (),
            {"ws_ping_interval": 5.0, "ws_ping_timeout": 8.0},
        )()
        PatchedProtocol(config, object(), {})

        self.assertEqual(config.ws_ping_interval, 5.0)
        self.assertEqual(config.ws_ping_timeout, 8.0)

    def test_state_event_payload_includes_full_snapshot(self) -> None:
        with server_main.state._lock:
            server_main.state.step = 9
            server_main.state.prices = {"AAPL": 101.0}
            server_main.state.spreads = {"AAPL": 0.1}
            server_main.state.trades = [{"symbol": "AAPL", "price": 101.0}]
            server_main.state.agent_values = {"mm-1": 100100.0}
            server_main.state.news = [{"symbol": "AAPL", "news": "x", "step": 9, "change_pct": 0.5}]
            server_main.state.agent_traces = [{"agent_id": "advisor-agent-1"}]
            server_main.state.advisor_cards = [{"symbol": "AAPL", "action": "观望"}]
            server_main.state.advisor_history = [{"symbol": "AAPL", "updated_step": 9}]
            server_main.state.llm_status = {"requested": False}
            server_main.state.runtime_status = {"state": "completed"}

        payload = server_main._state_event_payload("done")

        self.assertEqual(payload["type"], "done")
        self.assertEqual(payload["step"], 9)
        self.assertEqual(payload["prices"]["AAPL"], 101.0)
        self.assertEqual(payload["advisor_history"][0]["updated_step"], 9)
        self.assertEqual(payload["runtime_status"]["state"], "completed")

    def test_should_broadcast_tick_throttles_dense_midstream_updates(self) -> None:
        self.assertTrue(
            server_main._should_broadcast_tick(
                now_s=1.0,
                last_broadcast_s=None,
                interval_s=0.25,
                tick_step=1,
                total_steps=200,
            )
        )
        self.assertFalse(
            server_main._should_broadcast_tick(
                now_s=1.10,
                last_broadcast_s=1.0,
                interval_s=0.25,
                tick_step=9,
                total_steps=200,
            )
        )
        self.assertTrue(
            server_main._should_broadcast_tick(
                now_s=1.30,
                last_broadcast_s=1.0,
                interval_s=0.25,
                tick_step=10,
                total_steps=200,
            )
        )
        self.assertTrue(
            server_main._should_broadcast_tick(
                now_s=1.10,
                last_broadcast_s=1.0,
                interval_s=0.25,
                tick_step=200,
                total_steps=200,
            )
        )

    def test_http_auth_allows_loopback_without_token(self) -> None:
        self.assertIsNone(server_main._http_auth_error(DummyRequest()))

    def test_http_auth_rejects_remote_request_without_token(self) -> None:
        with patch.dict(os.environ, {"APP_API_TOKEN": ""}, clear=False):
            error = server_main._http_auth_error(
                DummyRequest(host="203.0.113.10")
            )

        self.assertEqual(
            error,
            (503, "Remote access disabled until APP_API_TOKEN is configured"),
        )

    def test_http_auth_accepts_remote_request_with_bearer_token(self) -> None:
        with patch.dict(os.environ, {"APP_API_TOKEN": "secret-token"}, clear=False):
            error = server_main._http_auth_error(
                DummyRequest(
                    host="203.0.113.10",
                    headers={
                        "origin": "http://localhost:5173",
                        "authorization": "Bearer secret-token",
                    },
                )
            )

        self.assertIsNone(error)

    def test_http_auth_rejects_disallowed_origin(self) -> None:
        error = server_main._http_auth_error(
            DummyRequest(
                host="127.0.0.1",
                headers={"origin": "https://evil.example"},
            )
        )

        self.assertEqual(error, (403, "Origin not allowed"))

    def test_websocket_auth_accepts_remote_query_token(self) -> None:
        with patch.dict(os.environ, {"APP_API_TOKEN": "secret-token"}, clear=False):
            error = server_main._websocket_auth_error(
                DummyAuthWebSocket(
                    host="203.0.113.10",
                    query_params={"token": "secret-token"},
                )
            )

        self.assertIsNone(error)

    def test_websocket_auth_rejects_remote_client_without_token(self) -> None:
        with patch.dict(os.environ, {"APP_API_TOKEN": "secret-token"}, clear=False):
            error = server_main._websocket_auth_error(
                DummyAuthWebSocket(host="203.0.113.10")
            )

        self.assertEqual(error, (4401, "Invalid or missing API token"))


if __name__ == "__main__":
    unittest.main()
