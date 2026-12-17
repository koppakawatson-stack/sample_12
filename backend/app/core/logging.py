"""Structured logging with automatic secret and credential redaction."""

import logging
import re
import sys


_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(AIza[0-9A-Za-z_-]{20,})"),
    re.compile(r"(sk-[A-Za-z0-9_-]{16,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9._-]+)", re.IGNORECASE),
    re.compile(r"((?:api_key|apikey|token|secret|password)\s*[=:]\s*)([^\s,;'\"]+)", re.IGNORECASE),
)


def redact_secrets(message: str) -> str:
    """Mask API keys, tokens, and credentials from log messages."""
    redacted = message
    for pattern in _SECRET_PATTERNS[:-1]:
        redacted = pattern.sub("[REDACTED]", redacted)
    redacted = _SECRET_PATTERNS[-1].sub(r"\1[REDACTED]", redacted)
    return redacted


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips sensitive values from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure root and application loggers with secret redaction."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    handler.addFilter(SecretRedactingFilter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(log_level)
    root_logger.addHandler(handler)

    # Quiet noisy third-party loggers unless debugging
    for noisy in ("httpx", "httpcore", "chromadb.telemetry", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
