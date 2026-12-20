
"""Offline unit tests for the Gemini integration."""

from unittest.mock import Mock, patch

import pytest

from langchain_core.messages import AIMessage

from src.config import Settings

from src.llm import (
    LLMError,
    create_llm,
    get_llm,
    extract_text,
    invoke_llm,
    get_token_usage,
)


@pytest.fixture
def settings(monkeypatch):
    """Return isolated test settings."""

    for name in Settings.model_fields:
        monkeypatch.delenv(
            name.upper(), raising=False
        )
        monkeypatch.delenv(
            name.lower(), raising=False
        )

    return Settings(
        _env_file=None,
        google_api_key="test-google-key",
        tavily_api_key="test-tavily-key",
    )


@pytest.mark.unit
def test_create_llm(settings):

    with patch(
        "src.llm.ChatGoogleGenerativeAI"
    ) as constructor:

        model = create_llm(settings)

        constructor.assert_called_once_with(
            model=settings.gemini_model,
            google_api_key="test-google-key",
            temperature=None,
            timeout=settings.gemini_timeout_seconds,
            max_retries=settings.gemini_max_retries,
            vertexai=False,
        )

        assert model is constructor.return_value


@pytest.mark.unit
def test_create_llm_default_settings(settings):

    with patch(
        "src.llm.get_settings",
        return_value=settings,
    ) as mocked_settings:

        with patch(
            "src.llm.ChatGoogleGenerativeAI"
        ):

            create_llm()

            mocked_settings.assert_called_once()


@pytest.mark.unit
def test_cached_llm():

    get_llm.cache_clear()

    try:
        with patch(
            "src.llm.create_llm"
        ) as factory:

            first = get_llm()
            second = get_llm()

            assert first is second

            factory.assert_called_once()

    finally:
        get_llm.cache_clear()


@pytest.mark.unit
def test_extract_string_response():

    response = AIMessage(
        content="  Hello, Vedant!  "
    )

    assert extract_text(response) == "Hello, Vedant!"


@pytest.mark.unit
def test_extract_structured_response():

    response = AIMessage(
        content=[
            {
                "type": "text",
                "text": "First paragraph.",
            },
            {
                "type": "text",
                "text": "Second paragraph.",
            },
        ]
    )

    assert extract_text(response) == (
        "First paragraph.\nSecond paragraph."
    )


@pytest.mark.unit
def test_extract_mixed_content():

    response = AIMessage(
        content=[
            "Plain text.",
            {
                "type": "text",
                "text": "Structured text.",
            },
            {
                "type": "reasoning",
                "reasoning": "Not part of the final answer.",
            },
        ]
    )

    assert extract_text(response) == (
        "Plain text.\nStructured text."
    )


@pytest.mark.unit
def test_extract_empty_response():

    response = AIMessage(content="")

    assert extract_text(response) == ""


@pytest.mark.unit
def test_extract_tool_only_response():

    response = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "calculator",
                "args": {"expression": "2 + 2"},
                "id": "call_001",
                "type": "tool_call",
            }
        ],
    )

    assert extract_text(response) == ""
    assert len(response.tool_calls) == 1


@pytest.mark.unit
def test_invoke_llm_success():

    model = Mock()

    expected = AIMessage(
        content="Successful response"
    )

    model.invoke.return_value = expected

    response = invoke_llm(
        "Test request",
        model=model,
    )

    assert response is expected

    model.invoke.assert_called_once_with(
        "Test request"
    )


@pytest.mark.unit
def test_invoke_default_model():

    model = Mock()

    model.invoke.return_value = AIMessage(
        content="Default model response"
    )

    with patch(
        "src.llm.get_llm",
        return_value=model,
    ):

        response = invoke_llm("Hello")

    assert extract_text(response) == (
        "Default model response"
    )


@pytest.mark.unit
def test_invoke_llm_failure():

    model = Mock()

    model.invoke.side_effect = TimeoutError(
        "Request timed out"
    )

    with pytest.raises(
        LLMError,
        match="TimeoutError",
    ):

        invoke_llm("Test request", model=model)


@pytest.mark.unit
def test_invoke_invalid_response():

    model = Mock()

    model.invoke.return_value = "Invalid response"

    with pytest.raises(
        LLMError,
        match="Unexpected response type",
    ):

        invoke_llm("Test request", model=model)


@pytest.mark.unit
def test_token_usage():

    response = AIMessage(
        content="Test",
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        },
    )

    assert get_token_usage(response) == {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
    }


@pytest.mark.unit
def test_missing_token_usage():

    response = AIMessage(content="Test")

    assert get_token_usage(response) == {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
