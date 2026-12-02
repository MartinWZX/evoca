"""Structured logging with secret redaction."""

from __future__ import annotations

import logging
import re

_SECRET_PATTERN = re.compile(
    r"(?i)((?:api[_-]?key|token|secret|password|authorization)\s*[:=]\s*['\"]?)([^\s'\";,]+)",
)


class SecretRedactionFilter(logging.Filter):
    """Mask potential API keys or tokens in log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SECRET_PATTERN.sub(r"\1***", record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: _SECRET_PATTERN.sub(r"\1***", str(v)) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    _SECRET_PATTERN.sub(r"\1***", a) if isinstance(a, str) else a
                    for a in record.args
                )
        return True


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        handler.addFilter(SecretRedactionFilter())
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
