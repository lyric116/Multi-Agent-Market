from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.experiments.demo import build_demo_bundle


class Step16DemoBundleTests(unittest.TestCase):
    def test_demo_bundle_writes_expected_files(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            artifacts = build_demo_bundle(output_dir=tempdir)

            for path in artifacts.values():
                self.assertTrue(Path(path).exists())

            bundle = json.loads(Path(artifacts["bundle_json"]).read_text(encoding="utf-8"))
            featured_ids = [item["scenario_id"] for item in bundle["featured_scenarios"]]
            self.assertEqual(featured_ids, ["A2", "B2", "C2", "D2"])
            self.assertIn("mock_mode_command", bundle)
            self.assertIn("outputs/experiments/demo_mock", bundle["mock_mode_command"])

    def test_demo_script_and_qa_cover_core_showcase_points(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            artifacts = build_demo_bundle(output_dir=tempdir)
            script_text = Path(artifacts["demo_script"]).read_text(encoding="utf-8")
            qa_text = Path(artifacts["qa_checklist"]).read_text(encoding="utf-8")

        self.assertIn("dashboard", script_text)
        self.assertIn("新闻", script_text)
        self.assertIn("风控", script_text)
        self.assertIn("Advisor", script_text)
        self.assertIn("报告", script_text)
        self.assertIn("mock", qa_text)
        self.assertIn("不构成实盘投资建议", qa_text)


if __name__ == "__main__":
    unittest.main()
