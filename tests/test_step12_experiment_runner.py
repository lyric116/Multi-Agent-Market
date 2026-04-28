from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from src.experiments.config import AgentSpec, ExperimentConfig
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
        {"date": "2024-01-03", "prices": {"AAPL": {"close": 102.5}}, "factors": {}},
        {"date": "2024-01-04", "prices": {"AAPL": {"close": 101.5}}, "factors": {}},
        {"date": "2024-01-05", "prices": {"AAPL": {"close": 103.0}}, "factors": {}},
    ]


def stub_rows_extended():
    return stub_rows() + [
        {"date": "2024-01-06", "prices": {"AAPL": {"close": 102.0}}, "factors": {}},
        {"date": "2024-01-07", "prices": {"AAPL": {"close": 104.0}}, "factors": {}},
    ]


def build_runner(
    tempdir: str,
    *,
    enable_news: bool = True,
    enable_risk: bool = True,
    agents: list[AgentSpec] | None = None,
    seed: int = 7,
    steps: int = 5,
    data_end: str = "2024-01-05",
) -> ExperimentRunner:
    config = ExperimentConfig(
        experiment_name="stubbed_run",
        symbols=["AAPL"],
        data_start="2024-01-01",
        data_end=data_end,
        initial_cash=100_000.0,
        steps=steps,
        random_seed=seed,
        enable_news=enable_news,
        enable_risk=enable_risk,
        agents=agents
        or [
            AgentSpec(
                type="market_maker",
                agent_id="mm-1",
                params={"spread_bps": 20.0, "order_size": 5, "target_position": 50},
            ),
            AgentSpec(
                type="random",
                agent_id="rand-1",
                params={"trade_prob": 1.0, "max_quantity": 2},
            ),
        ],
        enable_advisor_agent=True,
        output_path=str(Path(tempdir) / f"result_{seed}_{enable_news}_{enable_risk}.json"),
    )
    return ExperimentRunner(config)


class Step12ExperimentRunnerTests(unittest.TestCase):
    def test_same_config_and_seed_is_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            runner1 = build_runner(tempdir, seed=11)
            runner2 = build_runner(tempdir, seed=11)

            with patch.object(
                ExperimentRunner,
                "_build_data_feed",
                side_effect=lambda exchange: StubDataFeed(exchange, stub_rows()),
            ):
                result1 = runner1.run()
                result2 = runner2.run()

        self.assertEqual(result1["summary"]["trade_count"], result2["summary"]["trade_count"])
        self.assertEqual(result1["summary"]["risk_reject_count"], result2["summary"]["risk_reject_count"])
        self.assertEqual(result1["summary"]["final_agent_values"], result2["summary"]["final_agent_values"])

    def test_runner_passes_date_window_into_data_feed(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            runner = build_runner(tempdir, seed=19)

            with patch("src.experiments.runner.DataFeed") as datafeed_cls:
                runner._build_data_feed(exchange=object())

        _, kwargs = datafeed_cls.call_args
        self.assertEqual(kwargs["date_start"], "2024-01-01")
        self.assertEqual(kwargs["date_end"], "2024-01-05")

    def test_news_toggle_changes_news_results(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            runner_news_on = build_runner(tempdir, enable_news=True, seed=5)
            runner_news_off = build_runner(tempdir, enable_news=False, seed=5)

            with patch.object(
                ExperimentRunner,
                "_build_data_feed",
                side_effect=lambda exchange: StubDataFeed(exchange, stub_rows()),
            ):
                result_on = runner_news_on.run()
                result_off = runner_news_off.run()

        self.assertGreater(result_on["summary"]["news_event_count"], 0)
        self.assertEqual(result_off["summary"]["news_event_count"], 0)

    def test_risk_toggle_changes_reject_counts(self) -> None:
        agents = [
            AgentSpec(
                type="market_maker",
                agent_id="mm-1",
                params={"spread_bps": 20.0, "order_size": 5, "target_position": 50},
            ),
            AgentSpec(
                type="random",
                agent_id="rand-1",
                params={"trade_prob": 1.0, "max_quantity": 2, "initial_position_per_symbol": 10},
            ),
        ]
        rows = stub_rows_extended()
        with tempfile.TemporaryDirectory() as tempdir:
            runner_risk_on = build_runner(
                tempdir,
                enable_risk=True,
                agents=agents,
                seed=3,
                steps=len(rows),
                data_end="2024-01-07",
            )
            runner_risk_off = build_runner(
                tempdir,
                enable_risk=False,
                agents=agents,
                seed=3,
                steps=len(rows),
                data_end="2024-01-07",
            )

            with patch.object(
                ExperimentRunner,
                "_build_data_feed",
                side_effect=lambda exchange: StubDataFeed(exchange, rows),
            ):
                result_on = runner_risk_on.run()
                result_off = runner_risk_off.run()

        self.assertGreater(result_on["summary"]["risk_reject_count"], 0)
        self.assertEqual(result_off["summary"]["risk_reject_count"], 0)

    def test_agent_composition_changes_trade_behavior(self) -> None:
        only_mm = [
            AgentSpec(
                type="market_maker",
                agent_id="mm-1",
                params={"spread_bps": 20.0, "order_size": 5, "target_position": 50},
            )
        ]
        mm_and_random = [
            AgentSpec(
                type="market_maker",
                agent_id="mm-1",
                params={"spread_bps": 20.0, "order_size": 5, "target_position": 50},
            ),
            AgentSpec(
                type="random",
                agent_id="rand-1",
                params={"trade_prob": 1.0, "max_quantity": 2, "initial_position_per_symbol": 5},
            ),
        ]
        with tempfile.TemporaryDirectory() as tempdir:
            runner_mm = build_runner(tempdir, agents=only_mm, seed=17, enable_risk=False)
            runner_mm_random = build_runner(tempdir, agents=mm_and_random, seed=17, enable_risk=False)

            with patch.object(
                ExperimentRunner,
                "_build_data_feed",
                side_effect=lambda exchange: StubDataFeed(exchange, stub_rows()),
            ):
                result_mm = runner_mm.run()
                result_mm_random = runner_mm_random.run()

        self.assertNotEqual(result_mm["summary"]["trade_count"], result_mm_random["summary"]["trade_count"])

    def test_config_defaults_and_validation_errors_are_clear(self) -> None:
        config = ExperimentConfig(agents=[AgentSpec(type="market_maker", agent_id="mm-1")])
        self.assertEqual(config.initial_cash, 100_000.0)
        self.assertEqual(config.random_seed, 7)

        with self.assertRaises(ValidationError):
            ExperimentConfig(symbols=[], agents=[AgentSpec(type="market_maker", agent_id="mm-1")])

    def test_default_agent_mix_uses_more_active_rule_params(self) -> None:
        config = ExperimentConfig()

        self.assertEqual(config.agents[0].type, "market_maker")
        self.assertEqual(config.agents[0].params["spread_bps"], 12.0)
        self.assertEqual(config.agents[0].params["order_size"], 8)

        self.assertEqual(config.agents[1].type, "momentum")
        self.assertEqual(config.agents[1].params["lookback_period"], 3)
        self.assertEqual(config.agents[1].params["momentum_threshold"], 0.005)
        self.assertEqual(config.agents[1].params["order_size"], 12)


if __name__ == "__main__":
    unittest.main()
