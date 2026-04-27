"""
统一日志模块

Unified logging module for the entire application.
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from ..config import CONFIG

_STREAM_HANDLER: Optional[logging.Handler] = None
_FILE_HANDLER: Optional[logging.Handler] = None


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _coerce_positive_int(raw: Optional[str], default: int) -> int:
    if raw in (None, ""):
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def get_log_file_path() -> str:
    explicit_path = os.getenv("APP_LOG_FILE")
    if explicit_path:
        return str(Path(explicit_path).expanduser())

    default_dir = _project_root() / "outputs" / "logs"
    log_dir = Path(os.getenv("APP_LOG_DIR", str(default_dir))).expanduser()
    return str(log_dir / "app.log")


def _build_formatter() -> logging.Formatter:
    return logging.Formatter(CONFIG.logging.format)


def _get_stream_handler() -> logging.Handler:
    global _STREAM_HANDLER
    if _STREAM_HANDLER is None:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_build_formatter())
        _STREAM_HANDLER = handler
    return _STREAM_HANDLER


def _get_file_handler() -> logging.Handler:
    global _FILE_HANDLER
    if _FILE_HANDLER is None:
        log_path = Path(get_log_file_path())
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            log_path,
            maxBytes=_coerce_positive_int(os.getenv("APP_LOG_MAX_BYTES"), 5 * 1024 * 1024),
            backupCount=_coerce_positive_int(os.getenv("APP_LOG_BACKUP_COUNT"), 5),
            encoding="utf-8",
        )
        handler.setFormatter(_build_formatter())
        _FILE_HANDLER = handler
    return _FILE_HANDLER


def setup_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """
    创建并配置 logger

    Create and configure a logger instance.

    Args:
        name: logger名称（通常使用 __name__）
        level: 日志级别，默认从配置读取

    Returns:
        配置好的 logger 实例
    """
    logger = logging.getLogger(name)

    log_level = level or CONFIG.logging.level
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.propagate = False

    for handler in (_get_stream_handler(), _get_file_handler()):
        if handler not in logger.handlers:
            logger.addHandler(handler)

    return logger


# 模块级 logger（用于快速导入）
logger = setup_logger(__name__)
