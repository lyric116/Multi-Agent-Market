from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from src.data.pipeline import LOCK_EX, LOCK_SH, LOCK_UN, SnapshotStore


class RuntimeDataLockingTests(unittest.TestCase):
    def test_snapshot_store_save_uses_platform_lock_constants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SnapshotStore(tmpdir)
            frame = pd.DataFrame({"date": ["2024-01-01"]})
            fake_connection = MagicMock()

            with patch("src.data.pipeline.duckdb.connect", return_value=fake_connection):
                with patch("src.data.pipeline._flock") as flock_mock:
                    store.save(frame, "snapshots")

            self.assertEqual([call.args[1] for call in flock_mock.call_args_list], [LOCK_EX, LOCK_UN])

    def test_snapshot_store_read_uses_platform_lock_constants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = SnapshotStore(tmpdir)
            Path(store._database_path("snapshots")).touch()

            fake_connection = MagicMock()
            fake_cursor = MagicMock()
            fake_cursor.fetchone.return_value = (0,)
            fake_connection.execute.return_value = fake_cursor

            with patch("src.data.pipeline.duckdb.connect", return_value=fake_connection):
                with patch("src.data.pipeline._flock") as flock_mock:
                    result = store.read("snapshots")

            self.assertIsNone(result)
            self.assertEqual([call.args[1] for call in flock_mock.call_args_list], [LOCK_SH, LOCK_UN])


if __name__ == "__main__":
    unittest.main()
