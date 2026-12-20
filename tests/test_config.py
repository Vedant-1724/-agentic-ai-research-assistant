
"""Unit tests for application configuration."""

import pytest

from pydantic import ValidationError

from src.config import Settings, PROJECT_ROOT


@pytest.fixture
def valid_config(monkeypatch):
    """Create isolated configuration with fake credentials."""

    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name.lower(), raising=False)

    return {
        "_env_file": None,
        "google_api_key": "test-google-key",
        "tavily_api_key": "test-tavily-key",
    }


@pytest.mark.unit
def test_valid_configuration(valid_config):
    settings = Settings(**valid_config)

    assert settings.gemini_model == "gemini-3.6-flash"


@pytest.mark.unit
def test_google_api_key_loaded(valid_config):
    settings = Settings(**valid_config)

    assert (
        settings.google_api_key.get_secret_value()
        == "test-google-key"
    )


@pytest.mark.unit
def test_tavily_api_key_loaded(valid_config):
    settings = Settings(**valid_config)

    assert (
        settings.tavily_api_key.get_secret_value()
        == "test-tavily-key"
    )


@pytest.mark.unit
def test_api_key_masking(valid_config):
    settings = Settings(**valid_config)

    assert "test-google-key" not in repr(settings)
    assert "test-tavily-key" not in repr(settings)


@pytest.mark.unit
def test_missing_google_api_key(valid_config):
    valid_config.pop("google_api_key")

    with pytest.raises(ValidationError):
        Settings(**valid_config)


@pytest.mark.unit
def test_empty_api_key(valid_config):
    valid_config["google_api_key"] = ""

    with pytest.raises(ValidationError):
        Settings(**valid_config)


@pytest.mark.unit
def test_placeholder_api_key(valid_config):
    valid_config["tavily_api_key"] = (
        "your_tavily_api_key_here"
    )

    with pytest.raises(ValidationError):
        Settings(**valid_config)


@pytest.mark.unit
def test_invalid_temperature(valid_config):
    valid_config["gemini_temperature"] = -1.0

    with pytest.raises(ValidationError):
        Settings(**valid_config)


@pytest.mark.unit
def test_invalid_max_agent_steps(valid_config):
    valid_config["max_agent_steps"] = 0

    with pytest.raises(ValidationError):
        Settings(**valid_config)


@pytest.mark.unit
def test_invalid_max_tool_calls(valid_config):
    valid_config["max_tool_calls"] = 0

    with pytest.raises(ValidationError):
        Settings(**valid_config)


@pytest.mark.unit
def test_invalid_chunk_overlap(valid_config):
    valid_config["chunk_size"] = 100
    valid_config["chunk_overlap"] = 100

    with pytest.raises(ValidationError):
        Settings(**valid_config)


@pytest.mark.unit
def test_default_retrieval_configuration(valid_config):
    settings = Settings(**valid_config)

    assert settings.embedding_dimension == 384
    assert settings.chunk_size == 220
    assert settings.chunk_overlap == 40
    assert settings.retrieval_top_k == 3


@pytest.mark.unit
def test_project_paths(valid_config):
    settings = Settings(**valid_config)

    assert settings.documents_dir == (
        PROJECT_ROOT / "data" / "documents"
    )

    assert settings.chroma_db_dir == (
        PROJECT_ROOT / "artifacts" / "chroma_db"
    )


@pytest.mark.unit
def test_invalid_log_level(valid_config):
    valid_config["log_level"] = "INVALID"

    with pytest.raises(ValidationError):
        Settings(**valid_config)


@pytest.mark.unit
def test_external_tracing_disabled(valid_config):
    settings = Settings(**valid_config)

    assert settings.langsmith_tracing is False
