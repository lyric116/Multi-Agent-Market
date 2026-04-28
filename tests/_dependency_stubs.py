from __future__ import annotations

import sys
import types


def install() -> None:
    if "sortedcontainers" not in sys.modules:
        sortedcontainers = types.ModuleType("sortedcontainers")

        class SortedDict(dict):
            def __init__(self, key=None):
                super().__init__()
                self._key = key or (lambda value: value)

            def keys(self):
                return list(sorted(super().keys(), key=self._key))

            def peekitem(self, index: int = 0):
                key = self.keys()[index]
                return key, self[key]

        sortedcontainers.SortedDict = SortedDict
        sys.modules["sortedcontainers"] = sortedcontainers

    if "blinker" not in sys.modules:
        blinker = types.ModuleType("blinker")

        class _Signal:
            def __init__(self):
                self._receivers = []

            def connect(self, receiver, weak=False):
                self._receivers.append(receiver)

            def disconnect(self, receiver):
                if receiver in self._receivers:
                    self._receivers.remove(receiver)

            def send(self, sender, **kwargs):
                for receiver in list(self._receivers):
                    receiver(sender, **kwargs)

        class Namespace:
            def __init__(self):
                self._signals = {}

            def signal(self, name):
                if name not in self._signals:
                    self._signals[name] = _Signal()
                return self._signals[name]

        blinker.Namespace = Namespace
        sys.modules["blinker"] = blinker

    if "langchain" not in sys.modules:
        langchain = types.ModuleType("langchain")
        tools_module = types.ModuleType("langchain.tools")

        class BaseTool:
            def __init__(self, **kwargs):
                for key, value in kwargs.items():
                    setattr(self, key, value)

        tools_module.BaseTool = BaseTool
        langchain.tools = tools_module
        sys.modules["langchain"] = langchain
        sys.modules["langchain.tools"] = tools_module

    if "langchain_core" not in sys.modules:
        langchain_core = types.ModuleType("langchain_core")
        messages_module = types.ModuleType("langchain_core.messages")
        tools_module = types.ModuleType("langchain_core.tools")

        class _Message:
            def __init__(self, content=None, **kwargs):
                self.content = content
                self.kwargs = kwargs

        class HumanMessage(_Message):
            pass

        class SystemMessage(_Message):
            pass

        class ToolMessage(_Message):
            def __init__(self, content=None, tool_call_id=None, name=None, **kwargs):
                super().__init__(content=content, **kwargs)
                self.tool_call_id = tool_call_id
                self.name = name

        class BaseTool:
            def __init__(self, **kwargs):
                for key, value in kwargs.items():
                    setattr(self, key, value)

        messages_module.HumanMessage = HumanMessage
        messages_module.SystemMessage = SystemMessage
        messages_module.ToolMessage = ToolMessage
        tools_module.BaseTool = BaseTool
        langchain_core.messages = messages_module
        langchain_core.tools = tools_module
        sys.modules["langchain_core"] = langchain_core
        sys.modules["langchain_core.messages"] = messages_module
        sys.modules["langchain_core.tools"] = tools_module

    if "duckdb" not in sys.modules:
        duckdb = types.ModuleType("duckdb")
        duckdb.connect = lambda *args, **kwargs: None
        sys.modules["duckdb"] = duckdb

    if "pandas" not in sys.modules:
        pandas = types.ModuleType("pandas")
        pandas.DataFrame = object
        sys.modules["pandas"] = pandas

    if "dotenv" not in sys.modules:
        dotenv = types.ModuleType("dotenv")
        dotenv.load_dotenv = lambda *args, **kwargs: None
        sys.modules["dotenv"] = dotenv

    if "fastapi" not in sys.modules:
        fastapi = types.ModuleType("fastapi")
        middleware_module = types.ModuleType("fastapi.middleware")
        cors_module = types.ModuleType("fastapi.middleware.cors")

        class HTTPException(Exception):
            def __init__(self, status_code: int, detail: str):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        class WebSocketDisconnect(Exception):
            pass

        class Request:
            def __init__(self, headers=None, client=None, query_params=None):
                self.headers = headers or {}
                self.client = client
                self.query_params = query_params or {}

        class WebSocket:
            def __init__(self):
                self.headers = {}
                self.query_params = {}
                self.client = None

            async def accept(self):
                return None

            async def send_json(self, payload):
                return payload

            async def send_text(self, payload):
                return payload

            async def receive_text(self):
                return "ping"

            async def close(self, code=1000, reason=""):
                return {"code": code, "reason": reason}

        class FastAPI:
            def __init__(self, *args, **kwargs):
                pass

            def add_middleware(self, *args, **kwargs):
                return None

            def post(self, *args, **kwargs):
                def decorator(func):
                    return func

                return decorator

            def get(self, *args, **kwargs):
                def decorator(func):
                    return func

                return decorator

            def websocket(self, *args, **kwargs):
                def decorator(func):
                    return func

                return decorator

            def on_event(self, *args, **kwargs):
                def decorator(func):
                    return func

                return decorator

        class CORSMiddleware:
            pass

        fastapi.FastAPI = FastAPI
        fastapi.HTTPException = HTTPException
        fastapi.Request = Request
        fastapi.WebSocket = WebSocket
        fastapi.WebSocketDisconnect = WebSocketDisconnect
        cors_module.CORSMiddleware = CORSMiddleware
        middleware_module.cors = cors_module
        fastapi.middleware = middleware_module
        sys.modules["fastapi"] = fastapi
        sys.modules["fastapi.middleware"] = middleware_module
        sys.modules["fastapi.middleware.cors"] = cors_module
