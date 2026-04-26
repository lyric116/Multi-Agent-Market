from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiments.config import AgentSpec, ExperimentConfig
from src.experiments.metrics import build_experiment_metrics
from src.experiments.runner import ExperimentRunner


class StubDataFeed:
    def __init__(self, exchange, rows):
        self.exchange = exchange
        self.rows_data = list(rows)
        self.index = 0
        self.length = len(self.rows_data)

    def step(self):
        if self.index >= self.length:
            return None
        row = self.rows_data[self.index]
        for symbol, price_record in row.get("prices", {}).items():
            close_price = price_record.get("close")
            if close_price is not None:
                self.exchange.update_price(symbol, float(close_price))
        self.exchange.step()
        self.index += 1
        return row


def stub_rows():
    return [
        {"date": "2024-01-01", "prices": {"AAPL": {"close": 100.0}}, "factors": {}},
        {"date": "2024-01-02", "prices": {"AAPL": {"close": 101.0}}, "factors": {}},
        {"date": "2024-01-03", "prices": {"AAPL": {"close": 102.0}}, "factors": {}},
    ]


class Step13ExperimentMetricsTests(unittest.TestCase):
    def _build_config(
        self,
        *,
        enable_risk: bool = True,
        enable_advisor_agent: bool = True,
        agents: list[AgentSpec] | None = None,
    ) -> ExperimentConfig:
        return ExperimentConfig(
            experiment_name="metrics_case",
            symbols=["AAPL"],
            initial_cash=100_000.0,
            steps=3,
            enable_news=False,
            enable_risk=enable_risk,
            agents=agents
            or [
                AgentSpec(type="market_maker", agent_id="alpha", params={"initial_position_per_symbol": 0}),
            ],
            enable_advisor_agent=enable_advisor_agent,
            output_path="outputs/experiments/metrics_case.json",
        )

    def test_no_trade_single_agent_metrics_are_safe(self) -> None:
        config = self._build_config(enable_risk=False, enable_advisor_agent=False)
        snapshots = [
            {
                "step": 1,
                "date": "2024-01-01",
                "prices": {"AAPL": 100.0},
                "spreads": {"AAPL": 0.1},
                "volumes": {"AAPL": 0},
                "depths": {"AAPL": 10},
                "agent_values": {"alpha": 100_000.0},
            },
            {
                "step": 2,
                "date": "2024-01-02",
                "prices": {"AAPL": 100.0},
                "spreads": {"AAPL": 0.1},
                "volumes": {"AAPL": 0},
                "depths": {"AAPL": 10},
                "agent_values": {"alpha": 100_000.0},
            },
        ]
        final_accounts = {
            "alpha": {"cash": 100_000.0, "positions": {}, "portfolio_value": 100_000.0}
        }

        metrics = build_experiment_metrics(
            config=config,
            snapshots=snapshots,
            order_intents=[],
            order_acks=[],
            trade_events=[],
            risk_events=[],
            advisor_history=[],
            trace_history=[],
            final_accounts=final_accounts,
        )

        self.assertEqual(metrics["returns"]["initial_assets"], 100_000.0)
        self.assertEqual(metrics["returns"]["final_assets"], 100_000.0)
        self.assertEqual(metrics["returns"]["per_agent"]["alpha"]["total_return"], 0.0)
        self.assertEqual(metrics["risk"]["max_drawdown"], 0.0)
        self.assertEqual(metrics["risk"]["simple_sharpe"], 0.0)
        self.assertEqual(metrics["trading_behavior"]["total_trades"], 0)
        self.assertEqual(metrics["trading_behavior"]["turnover"], 0.0)

    def test_multi_agent_metrics_group_correctly_and_drawdown_is_reasonable(self) -> None:
        config = self._build_config(
            agents=[
                AgentSpec(type="market_maker", agent_id="alpha", params={"initial_position_per_symbol": 0}),
                AgentSpec(type="random", agent_id="beta", params={"initial_position_per_symbol": 0}),
            ]
        )
        snapshots = [
            {
                "step": 1,
                "date": "2024-01-01",
                "prices": {"AAPL": 100.0},
                "spreads": {"AAPL": 0.1},
                "volumes": {"AAPL": 5},
                "depths": {"AAPL": 20},
                "agent_values": {"alpha": 110_000.0, "beta": 100_000.0},
            },
            {
                "step": 2,
                "date": "2024-01-02",
                "prices": {"AAPL": 95.0},
                "spreads": {"AAPL": 0.12},
                "volumes": {"AAPL": 8},
                "depths": {"AAPL": 18},
                "agent_values": {"alpha": 95_000.0, "beta": 102_000.0},
            },
            {
                "step": 3,
                "date": "2024-01-03",
                "prices": {"AAPL": 105.0},
                "spreads": {"AAPL": 0.08},
                "volumes": {"AAPL": 10},
                "depths": {"AAPL": 25},
                "agent_values": {"alpha": 120_000.0, "beta": 101_000.0},
            },
        ]
        order_intents = [
            {"agent_id": "alpha", "side": "buy", "quantity": 5, "symbol": "AAPL"},
            {"agent_id": "beta", "side": "sell", "quantity": 5, "symbol": "AAPL"},
        ]
        order_acks = [
            {
                "agent_id": "alpha",
                "filled_quantity": 5,
                "remaining_quantity": 0,
                "quantity": 5,
                "status": "filled",
            },
            {
                "agent_id": "beta",
                "filled_quantity": 5,
                "remaining_quantity": 0,
                "quantity": 5,
                "status": "filled",
            },
        ]
        trade_events = [
            {
                "symbol": "AAPL",
                "price": 100.0,
                "quantity": 5,
                "timestamp": 1.0,
                "buyer_id": "alpha",
                "seller_id": "beta",
            }
        ]
        risk_events = [{"agent_id": "beta", "reason": "下单频率超限: 3 >= 3 in 5 ticks"}]
        trace_history = [
            {"agent_id": "alpha", "final_action": "hold"},
            {"agent_id": "beta", "final_action": "submit_order"},
        ]
        advisor_history = [
            {"symbol": "AAPL", "action": "买入", "confidence": 72, "current_price": 100.0, "updated_step": 1},
            {"symbol": "AAPL", "action": "观望", "confidence": 30, "current_price": 95.0, "updated_step": 2},
        ]
        final_accounts = {
            "alpha": {"cash": 119_475.0, "positions": {"AAPL": 5}, "portfolio_value": 120_000.0},
            "beta": {"cash": 101_000.0, "positions": {}, "portfolio_value": 101_000.0},
        }

        metrics = build_experiment_metrics(
            config=config,
            snapshots=snapshots,
            order_intents=order_intents,
            order_acks=order_acks,
            trade_events=trade_events,
            risk_events=risk_events,
            advisor_history=advisor_history,
            trace_history=trace_history,
            final_accounts=final_accounts,
        )

        self.assertEqual(set(metrics["returns"]["per_agent"].keys()), {"alpha", "beta"})
        self.assertEqual(metrics["trading_behavior"]["per_agent"]["alpha"]["buy_orders"], 1)
        self.assertEqual(metrics["trading_behavior"]["per_agent"]["beta"]["sell_orders"], 1)
        self.assertEqual(metrics["trading_behavior"]["rejected_orders"], 1)
        self.assertAlmostEqual(metrics["risk"]["max_drawdown"], 0.0619, places=4)
        self.assertEqual(metrics["risk_controls"]["reject_reasons"]["下单频率超限"], 1)
        self.assertEqual(metrics["advisor"]["buy_suggestions"], 1)
        self.assertEqual(metrics["advisor"]["hold_suggestions"], 1)

    def test_risk_disabled_metrics_show_disabled_state(self) -> None:
        config = self._build_config(enable_risk=False)
        metrics = build_experiment_metrics(
            config=config,
            snapshots=[],
            order_intents=[],
            order_acks=[],
            trade_events=[],
            risk_events=[],
            advisor_history=[],
            trace_history=[],
            final_accounts={"alpha": {"cash": 100_000.0, "positions": {}, "portfolio_value": 100_000.0}},
        )

        self.assertFalse(metrics["risk_controls"]["enabled"])
        self.assertEqual(metrics["risk_controls"]["status"], "disabled")
        self.assertEqual(metrics["risk_controls"]["check_count"], 0)
        self.assertEqual(metrics["risk_controls"]["reject_count"], 0)

    def test_advisor_disabled_metrics_show_disabled_state(self) -> None:
        config = self._build_config(enable_advisor_agent=False)
        metrics = build_experiment_metrics(
            config=config,
            snapshots=[],
            order_intents=[],
            order_acks=[],
            trade_events=[],
            risk_events=[],
            advisor_history=[],
            trace_history=[],
            final_accounts={"alpha": {"cash": 100_000.0, "positions": {}, "portfolio_value": 100_000.0}},
        )

        self.assertFalse(metrics["advisor"]["enabled"])
        self.assertEqual(metrics["advisor"]["status"], "disabled")
        self.assertIsNone(metrics["advisor"]["avg_confidence"])
        self.assertIsNone(metrics["advisor"]["avg_forward_return"])

    def test_runner_emits_metrics_and_snapshot_market_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            config = ExperimentConfig(
                experiment_name="runner_metrics_case",
                symbols=["AAPL"],
                data_start="2024-01-01",
                data_end="2024-01-03",
                initial_cash=100_000.0,
                steps=3,
                enable_news=False,
                enable_risk=False,
                agents=[
                    AgentSpec(
                        type="market_maker",
                        agent_id="mm-1",
                        params={"spread_bps": 20.0, "order_size": 5, "target_position": 50},
                    )
                ],
                enable_advisor_agent=True,
                output_path=str(Path(tempdir) / "runner_metrics_case.json"),
            )
            runner = ExperimentRunner(config)

            with patch.object(
                ExperimentRunner,
                "_build_data_feed",
                side_effect=lambda exchange: StubDataFeed(exchange, stub_rows()),
            ):
                result = runner.run()

        self.assertIn("metrics", result)
        self.assertEqual(result["metrics"]["advisor"]["enabled"], True)
        self.assertIn("volumes", result["snapshots"][0])
        self.assertIn("depths", result["snapshots"][0])
        self.assertEqual(result["snapshots"][0]["date"], "2024-01-01")


if __name__ == "__main__":
    unittest.main()
