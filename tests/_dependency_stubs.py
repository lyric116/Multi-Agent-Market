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
