from __future__ import annotations

import uuid
import unittest
from pathlib import Path

from src.utils.logger import get_log_file_path, setup_logger


class LoggingFileOutputTests(unittest.TestCase):
    def test_logs_are_written_to_disk(self) -> None:
        logger = setup_logger(f"tests.logging.{uuid.uuid4().hex}")
        message = f"log-file-smoke-{uuid.uuid4().hex}"

        logger.info(message)
        for handler in logger.handlers:
            flush = getattr(handler, "flush", None)
            if callable(flush):
                flush()

        log_path = Path(get_log_file_path())
        self.assertTrue(log_path.exists())
        self.assertIn(message, log_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
