"""Unit tests for configuration validation and secret-safe logging."""

import logging

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.logging import SecretRedactingFilter, redact_secrets


def test_default_settings_are_valid(tmp_path):
    settings = Settings(
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        chroma_persist_dir=tmp_path / "data" / "chroma_db",
    )
    settings.ensure_directories()
    assert settings.data_dir.exists()
    assert settings.upload_dir.exists()
    assert settings.chroma_persist_dir.exists()
    assert settings.max_file_size_bytes == 25 * 1024 * 1024
    assert settings.api_prefix == "/api"


def test_cors_origins_parsing_from_csv():
    settings = Settings(cors_origins="http://localhost:5173, https://app.example.com")
    assert settings.cors_origins == ["http://localhost:5173", "https://app.example.com"]


def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        Settings(chunk_size_tokens=200, chunk_overlap_tokens=200)


def test_secret_str_does_not_leak_in_repr():
    settings = Settings(
        gemini_api_key="AIzaSyDummySecretValue1234567890",
        openai_api_key="sk-dummy-secret-value-1234567890",
    )
    rendered = repr(settings)
    assert "AIzaSyDummySecretValue1234567890" not in rendered
    assert "sk-dummy-secret-value-1234567890" not in rendered


def test_redact_secrets_masks_api_keys_and_tokens():
    sample = (
        "Failed calling provider with key=AIzaSyTestKey123456789012345 "
        "and openai sk-proj1234567890abcdef and Bearer my.jwt.token"
    )
    cleaned = redact_secrets(sample)
    assert "AIzaSyTestKey123456789012345" not in cleaned
    assert "sk-proj1234567890abcdef" not in cleaned
    assert "my.jwt.token" not in cleaned
    assert "[REDACTED]" in cleaned


def test_logging_filter_redacts_record_args():
    flt = SecretRedactingFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Token error: %s",
        args=("sk-secretkey123456789012",),
        exc_info=None,
    )
    assert flt.filter(record) is True
    assert "sk-secretkey123456789012" not in record.args[0]
