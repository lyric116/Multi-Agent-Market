from __future__ import annotations

import unittest

from src import Exchange, Simulation
from src.environment.event_hub import EV_ORDER_ACK, EventHub
from src.market.models.order import OrderSide, OrderType


class DummyAgent:
    def __init__(self) -> None:
        self.step_count = 0

    def step(self) -> None:
        self.step_count += 1


class RuntimeDiagnosticsSimulationTests(unittest.TestCase):
    def test_simulation_emits_runtime_status_events(self) -> None:
        events = []
        sim = Simulation(
            exchange=Exchange(initial_cash=5_000.0, hub=EventHub()),
            symbols=["AAPL"],
            initial_cash=5_000.0,
            hub=EventHub(),
            runtime_status_callback=events.append,
        )
        try:
            agent = DummyAgent()
            sim.register_agent(agent, agent_id="agent-1")

            stats = sim.step()

            event_names = [event["event"] for event in events]
            self.assertEqual(stats["step"], 1)
            self.assertIn("simulation_step_started", event_names)
            self.assertIn("agent_step_started", event_names)
            self.assertIn("agent_step_finished", event_names)
            self.assertIn("simulation_step_finished", event_names)
        finally:
            sim.close()

    def test_reset_stops_old_exchange_consumer_before_replacing_exchange(self) -> None:
        hub = EventHub()
        sim = Simulation(
            exchange=Exchange(initial_cash=5_000.0, hub=hub),
            symbols=["AAPL"],
            initial_cash=5_000.0,
            hub=hub,
        )
        try:
            sim.register_agent(DummyAgent(), agent_id="agent-1")
            order_acks = []
            hub.on(EV_ORDER_ACK, lambda msg: order_acks.append(msg["payload"]))

            sim.reset()
            sim.exchange.publish_order_cmd(
                agent_id="agent-1",
                symbol="AAPL",
                order_type=OrderType.LIMIT,
                side=OrderSide.BUY,
                quantity=1,
                price=100.0,
                cmd_id="reset-cmd-1",
            )

            self.assertEqual(len(order_acks), 1)
            self.assertEqual(order_acks[0]["cmd_id"], "reset-cmd-1")
        finally:
            sim.close()


if __name__ == "__main__":
    unittest.main()
