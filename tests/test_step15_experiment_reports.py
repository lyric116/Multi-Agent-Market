from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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


def report_rows():
    return [
        {"date": "2024-01-01", "prices": {"AAPL": {"close": 100.0}}, "factors": {}},
        {"date": "2024-01-02", "prices": {"AAPL": {"close": 104.0}}, "factors": {}},
        {"date": "2024-01-03", "prices": {"AAPL": {"close": 98.0}}, "factors": {}},
        {"date": "2024-01-04", "prices": {"AAPL": {"close": 106.0}}, "factors": {}},
        {"date": "2024-01-05", "prices": {"AAPL": {"close": 101.0}}, "factors": {}},
    ]


class Step15ExperimentReportsTests(unittest.TestCase):
    def _build_runner(self, tempdir: str) -> ExperimentRunner:
        config = ExperimentConfig(
            experiment_name="report_case",
            symbols=["AAPL"],
            data_start="2024-01-01",
            data_end="2024-01-05",
            initial_cash=100_000.0,
            steps=5,
            random_seed=29,
            enable_news=True,
            enable_risk=True,
            agents=[
                AgentSpec(type="market_maker", agent_id="mm-1"),
                AgentSpec(
                    type="momentum",
                    agent_id="mom-1",
                    params={"lookback_period": 2, "momentum_threshold": 0.0, "order_size": 10},
                ),
            ],
            enable_advisor_agent=True,
            output_path=str(Path(tempdir) / "report_case.json"),
        )
        return ExperimentRunner(config)

    def test_runner_generates_report_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            runner = self._build_runner(tempdir)
            with patch.object(
                ExperimentRunner,
                "_build_data_feed",
                side_effect=lambda exchange: StubDataFeed(exchange, report_rows()),
            ):
                result = runner.run()

            artifacts = result["artifacts"]
            report_path = Path(artifacts["report_markdown"])
            chart_path = Path(artifacts["chart_data"])
            summary_path = Path(artifacts["presentation_summary"])

            self.assertTrue(report_path.exists())
            self.assertTrue(chart_path.exists())
            self.assertTrue(summary_path.exists())

            report_text = report_path.read_text(encoding="utf-8")
            self.assertIn("# 实验报告：report_case", report_text)
            self.assertIn("## 交易行为统计", report_text)
            self.assertIn("## 局限性说明", report_text)
            self.assertIn("不构成实盘投资建议", report_text)

    def test_chart_data_and_summary_correspond_to_raw_results(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            runner = self._build_runner(tempdir)
            with patch.object(
                ExperimentRunner,
                "_build_data_feed",
                side_effect=lambda exchange: StubDataFeed(exchange, report_rows()),
            ):
                result = runner.run()

            chart_data = json.loads(Path(result["artifacts"]["chart_data"]).read_text(encoding="utf-8"))
            summary = json.loads(
                Path(result["artifacts"]["presentation_summary"]).read_text(encoding="utf-8")
            )

        self.assertEqual(result["summary"]["trade_count"], len(result["trade_events"]))
        self.assertEqual(
            len(chart_data["price_series"]),
            sum(len(snapshot.get("prices", {})) for snapshot in result["snapshots"]),
        )
        self.assertEqual(
            sum(chart_data["risk_reject_reasons"].values()),
            result["summary"]["risk_reject_count"],
        )
        self.assertIn("headline", summary)
        self.assertTrue(summary["headline"])
        self.assertTrue(any("模拟" in caveat for caveat in summary["caveats"]))
        self.assertTrue(any("不构成实盘投资建议" in caveat for caveat in summary["caveats"]))


if __name__ == "__main__":
    unittest.main()
