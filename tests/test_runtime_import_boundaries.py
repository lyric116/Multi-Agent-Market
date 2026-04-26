from __future__ import annotations

import importlib
import sys
import unittest


class RuntimeImportBoundaryTests(unittest.TestCase):
    def _clear_modules(self) -> None:
        for name in [
            "duckdb",
            "src",
            "src.data",
            "src.data.pipeline",
            "src.agents",
            "src.agents.llm_factory",
        ]:
            sys.modules.pop(name, None)

    def setUp(self) -> None:
        self._clear_modules()

    def tearDown(self) -> None:
        self._clear_modules()

    def test_import_src_is_lazy_and_does_not_pull_duckdb(self) -> None:
        src = importlib.import_module("src")

        self.assertNotIn("duckdb", sys.modules)

        _ = src.Exchange

        self.assertNotIn("duckdb", sys.modules)

    def test_importing_llm_factory_does_not_require_duckdb(self) -> None:
        module = importlib.import_module("src.agents.llm_factory")

        self.assertTrue(hasattr(module, "LLMConfig"))
        self.assertNotIn("duckdb", sys.modules)

    def test_snapshot_store_loads_duckdb_only_when_requested(self) -> None:
        src = importlib.import_module("src")

        _ = src.SnapshotStore

        self.assertIn("duckdb", sys.modules)


if __name__ == "__main__":
    unittest.main()
