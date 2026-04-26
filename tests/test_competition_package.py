from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.experiments.package import build_competition_package


class CompetitionPackageTests(unittest.TestCase):
    def test_build_competition_package_writes_expected_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            fake_showcase_summary = {
                "case_ids": ["A1", "A2", "B1", "B2", "C1", "C2", "C3", "D1", "D2"],
                "summary_path": str(Path(tempdir) / "showcase" / "showcase_suite_summary.json"),
            }
            fake_demo_bundle = {
                "bundle_json": str(Path(tempdir) / "demo" / "demo_bundle.json"),
                "demo_script": str(Path(tempdir) / "demo" / "demo_script.md"),
                "qa_checklist": str(Path(tempdir) / "demo" / "qa_checklist.md"),
                "backup_recording_plan": str(Path(tempdir) / "demo" / "backup_recording_plan.md"),
            }

            Path(fake_showcase_summary["summary_path"]).parent.mkdir(parents=True, exist_ok=True)
            Path(fake_showcase_summary["summary_path"]).write_text("{}", encoding="utf-8")
            Path(fake_demo_bundle["bundle_json"]).parent.mkdir(parents=True, exist_ok=True)
            for artifact_path in fake_demo_bundle.values():
                Path(artifact_path).write_text("artifact", encoding="utf-8")

            with patch(
                "src.experiments.package.run_showcase_suite",
                return_value=fake_showcase_summary,
            ), patch(
                "src.experiments.package.build_demo_bundle",
                return_value=fake_demo_bundle,
            ):
                artifacts = build_competition_package(output_dir=tempdir)

            acceptance_path = Path(artifacts["acceptance_checklist"])
            index_path = Path(artifacts["delivery_index"])
            self.assertTrue(acceptance_path.exists())
            self.assertTrue(index_path.exists())

            acceptance_text = acceptance_path.read_text(encoding="utf-8")
            self.assertIn("## 最终验收清单", acceptance_text.replace("# ", "## ", 1))
            self.assertIn("不构成实盘投资建议", acceptance_text)
            self.assertIn("Showcase 覆盖 case", acceptance_text)

            delivery_index = json.loads(index_path.read_text(encoding="utf-8"))
            self.assertEqual(
                delivery_index["boundary_statement"],
                "系统定位为模拟研究与演示平台，不构成实盘投资建议。",
            )
            self.assertEqual(len(delivery_index["real_world_value"]), 4)


if __name__ == "__main__":
    unittest.main()
