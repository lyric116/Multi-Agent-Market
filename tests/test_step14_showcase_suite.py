from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiments.runner import ExperimentRunner
from src.experiments.showcase import build_showcase_scenarios, run_showcase_suite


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


def showcase_rows():
    return [
        {"date": "2024-01-01", "prices": {"AAPL": {"close": 100.0}}, "factors": {}},
        {"date": "2024-01-02", "prices": {"AAPL": {"close": 103.5}}, "factors": {}},
        {"date": "2024-01-03", "prices": {"AAPL": {"close": 97.0}}, "factors": {}},
        {"date": "2024-01-04", "prices": {"AAPL": {"close": 105.0}}, "factors": {}},
        {"date": "2024-01-05", "prices": {"AAPL": {"close": 101.0}}, "factors": {}},
    ]


class _UnconfiguredLLM:
    def is_configured(self) -> bool:
        return False


class Step14ShowcaseSuiteTests(unittest.TestCase):
    def _scenario(self, tempdir: str, scenario_id: str):
        scenarios = build_showcase_scenarios(output_dir=tempdir)
        return next(scenario for scenario in scenarios if scenario.scenario_id == scenario_id)

    def _run_scenario(self, tempdir: str, scenario_id: str, *, llm_unavailable: bool = False):
        scenario = self._scenario(tempdir, scenario_id)
        patches = [
            patch.object(
                ExperimentRunner,
                "_build_data_feed",
                side_effect=lambda exchange: StubDataFeed(exchange, showcase_rows()),
            )
        ]
        if llm_unavailable:
            patches.append(
                patch("src.experiments.runner.LLMConfig.from_env", return_value=_UnconfiguredLLM())
            )

        with patches[0]:
            if len(patches) == 2:
                with patches[1]:
                    return ExperimentRunner(scenario.config).run()
            return ExperimentRunner(scenario.config).run()

    def test_showcase_scenarios_cover_all_groups(self) -> None:
        scenarios = build_showcase_scenarios(output_dir="outputs/experiments/showcase_test")
        ids = {scenario.scenario_id for scenario in scenarios}
        self.assertEqual(ids, {"A1", "A2", "B1", "B2", "C1", "C2", "C3", "D1", "D2"})

        c2 = next(scenario for scenario in scenarios if scenario.scenario_id == "C2")
        d2 = next(scenario for scenario in scenarios if scenario.scenario_id == "D2")
        self.assertTrue(c2.config.llm.enable_llm_agents)
        self.assertEqual(c2.config.llm.fallback_mode, "mock")
        self.assertEqual({spec.type for spec in d2.config.agents}, {"market_maker", "bull", "bear", "mock_evaluator"})

    def test_group_a_news_outputs_are_comparable_and_trace_contains_news(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            summary = None
            with patch.object(
                ExperimentRunner,
                "_build_data_feed",
                side_effect=lambda exchange: StubDataFeed(exchange, showcase_rows()),
            ):
                summary = run_showcase_suite(output_dir=tempdir, scenario_ids=["A1", "A2"])

            result_a2 = self._run_scenario(tempdir, "A2")
            self.assertTrue(Path(summary["summary_path"]).exists())

        self.assertIn("A", summary["comparisons"])
        self.assertEqual(summary["comparisons"]["A"]["case_ids"], ["A1", "A2"])
        self.assertGreater(result_a2["summary"]["news_event_count"], 0)
        strategy_traces = [
            trace for trace in result_a2["trace_history"] if trace.get("agent_type") == "MockStrategyAgent"
        ]
        self.assertTrue(strategy_traces)
        self.assertGreater(len(strategy_traces[-1]["observation"].get("recent_news", [])), 0)
        self.assertTrue(
            any("新闻" in card.get("reason", "") for card in result_a2["advisor_history"])
        )

    def test_group_b_risk_toggle_changes_reject_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            result_b1 = self._run_scenario(tempdir, "B1")
            result_b2 = self._run_scenario(tempdir, "B2")

        self.assertEqual(result_b1["summary"]["risk_reject_count"], 0)
        self.assertGreater(result_b2["summary"]["risk_reject_count"], 0)
        self.assertTrue(result_b2["risk_events"])
        self.assertIn("reject_reasons", result_b2["metrics"]["risk_controls"])

    def test_group_c_llm_cases_fallback_to_mock_when_llm_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            result_c2 = self._run_scenario(tempdir, "C2", llm_unavailable=True)

        self.assertTrue(
            any(trace.get("agent_type") == "MockStrategyAgent" for trace in result_c2["trace_history"])
        )
        self.assertGreaterEqual(result_c2["metrics"]["trading_behavior"]["hold_decisions"], 0)

    def test_group_d_debate_agents_produce_distinct_views_and_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            result_d2 = self._run_scenario(tempdir, "D2")

        bull_traces = [trace for trace in result_d2["trace_history"] if trace.get("agent_type") == "BullAgent"]
        bear_traces = [trace for trace in result_d2["trace_history"] if trace.get("agent_type") == "BearAgent"]
        evaluator_traces = [
            trace for trace in result_d2["trace_history"] if trace.get("agent_type") == "MockEvaluatorAgent"
        ]
        self.assertTrue(bull_traces)
        self.assertTrue(bear_traces)
        self.assertNotEqual(bull_traces[-1]["final_response"], bear_traces[-1]["final_response"])
        latest_card = result_d2["advisor_history"][-1]
        self.assertIn("空头观点", latest_card.get("counter_view", ""))
        self.assertNotEqual(
            latest_card.get("debate_summary", {}).get("bull_view"),
            latest_card.get("debate_summary", {}).get("bear_view"),
        )
        self.assertTrue(
            any(trace.get("final_action") in {"evaluation", "evaluation_pending"} for trace in evaluator_traces)
        )


if __name__ == "__main__":
    unittest.main()
