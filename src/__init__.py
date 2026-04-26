from __future__ import annotations

import importlib

_EXPORTS = {
    "DataLoader": (".data.pipeline", "DataLoader"),
    "DataFeed": (".data.pipeline", "DataFeed"),
    "SnapshotStore": (".data.pipeline", "SnapshotStore"),
    "Simulation": (".environment.simulation", "Simulation"),
    "Exchange": (".market.models.exchange", "Exchange"),
    "EventHub": (".environment.event_hub", "EventHub"),
    "QueueDispatcher": (".environment.dispatchers", "QueueDispatcher"),
    "KafkaBridge": (".environment.kafka_bridge", "KafkaBridge"),
    "Idem": (".environment.dispatchers", "Idem"),
    "AuditWriter": (".environment.dispatchers", "AuditWriter"),
    "RiskWatcher": (".environment.dispatchers", "RiskWatcher"),
    "EV_DATA": (".environment.event_hub", "EV_DATA"),
    "EV_SNAPSHOT": (".environment.event_hub", "EV_SNAPSHOT"),
    "EV_ORDER_CMD": (".environment.event_hub", "EV_ORDER_CMD"),
    "EV_ORDER_INTENT": (".environment.event_hub", "EV_ORDER_INTENT"),
    "EV_ORDER_APPROVED": (".environment.event_hub", "EV_ORDER_APPROVED"),
    "EV_ORDER_ACK": (".environment.event_hub", "EV_ORDER_ACK"),
    "EV_ORDER_REJECT": (".environment.event_hub", "EV_ORDER_REJECT"),
    "EV_ORDER_EXECUTED": (".environment.event_hub", "EV_ORDER_EXECUTED"),
    "EV_TRADE": (".environment.event_hub", "EV_TRADE"),
    "EV_AUDIT": (".environment.event_hub", "EV_AUDIT"),
    "EV_NEWS": (".environment.event_hub", "EV_NEWS"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attr_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module '{__name__}' has no attribute {name}") from exc

    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
