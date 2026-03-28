import logging
import os
from pathlib import Path
from typing import Literal

CUSTOM_LOG_FILE = "custom.debug.log"
_CUSTOM_LOGGER_NAME = "magic_chatbot.custom"
_custom_logger: logging.Logger | None = None


def _custom_log_enabled() -> bool:
    return os.getenv("ENABLE_CUSTOM_DEBUG_LOG", "").strip().lower() in ("1", "true", "yes")


def initialize_custom_log_file(clear: bool = False) -> None:
    """Ensure the custom log file exists and optionally clear it."""
    if not _custom_log_enabled():
        return
    path = Path(CUSTOM_LOG_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    if clear:
        path.write_text("", encoding="utf-8")
    elif not path.exists():
        path.touch()


def _get_custom_logger() -> logging.Logger:
    global _custom_logger
    if _custom_logger is not None:
        return _custom_logger

    logger = logging.getLogger(_CUSTOM_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.FileHandler(CUSTOM_LOG_FILE, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")
        )
        logger.addHandler(handler)

    _custom_logger = logger
    return logger


def log_custom(
    level: Literal["debug", "info", "warning"],
    message: str,
    *args,
    **kwargs,
) -> None:
    """Write custom tool logs to custom.debug.log without propagating to root logging."""
    if not _custom_log_enabled():
        return
    logger = _get_custom_logger()
    if level == "debug":
        logger.debug(message, *args, **kwargs)
    elif level == "info":
        logger.info(message, *args, **kwargs)
    elif level == "warning":
        logger.warning(message, *args, **kwargs)
    else:
        raise ValueError(f"Unsupported custom log level: {level}")
