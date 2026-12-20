
"""Offline tests for the Tavily web search tool."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pydantic import SecretStr

from src.tools.web_search import (
    WebSearchError,
    create_search_client,
    get_search_client,
    search_web,
    web_search,
    MAX_QUERY_LENGTH,
    MAX_CONTENT_LENGTH,
    MAX_TITLE_LENGTH,
    SEARCH_TIMEOUT_SECONDS,
)


@pytest.fixture
def mock_client(monkeypatch):
    """Provide a fake Tavily client and configuration."""

    settings = SimpleNamespace(
        tavily_api_key=SecretStr("test-tavily-key"),
        tavily_max_results=5,
    )

    monkeypatch.setattr(
        "src.tools.web_search.get_settings",
        lambda: settings,
    )

    client = Mock()

    client.search.return_value = {
        "query": "What is Python?",
        "results": [
            {
                "title": "Python Documentation",
                "url": "https://docs.python.org/3/",
                "content": (
                    "Python is a high-level "
                    "programming language."
                ),
                "score": 0.95,
            },
            {
                "title": "Python Tutorial",
                "url": "https://docs.python.org/3/tutorial/",
                "content": (
                    "The official Python tutorial."
                ),
                "score": 0.89,
            },
        ],
    }

    monkeypatch.setattr(
        "src.tools.web_search.get_search_client",
        lambda: client,
    )

    return client


@pytest.mark.unit
def test_successful_search(mock_client):

    result = search_web(
        "What is Python?",
        max_results=2,
    )

    assert result["status"] == "success"
    assert result["query"] == "What is Python?"
    assert result["result_count"] == 2

    first = result["results"][0]

    assert first["title"] == "Python Documentation"
    assert first["url"] == "https://docs.python.org/3/"
    assert first["score"] == 0.95


@pytest.mark.unit
def test_default_result_limit(mock_client):

    search_web("Python documentation")

    assert (
        mock_client.search.call_args.kwargs["max_results"]
        == 5
    )


@pytest.mark.unit
def test_configured_result_ceiling(mock_client):

    search_web(
        "Python documentation",
        max_results=20,
    )

    assert (
        mock_client.search.call_args.kwargs["max_results"]
        == 5
    )


@pytest.mark.unit
def test_search_request_parameters(mock_client):

    search_web("  Python documentation  ", 3)

    mock_client.search.assert_called_once_with(
        query="Python documentation",
        max_results=3,
        search_depth="basic",
        include_answer=False,
        include_raw_content=False,
        include_images=False,
        auto_parameters=False,
        timeout=SEARCH_TIMEOUT_SECONDS,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        123,
        "x" * (MAX_QUERY_LENGTH + 1),
    ],
)
def test_invalid_queries(mock_client, query):

    with pytest.raises(WebSearchError):
        search_web(query)

    mock_client.search.assert_not_called()


@pytest.mark.unit
@pytest.mark.parametrize(
    "max_results",
    [0, -1, 21, True, 1.5],
)
def test_invalid_result_limits(
    mock_client,
    max_results,
):

    with pytest.raises(WebSearchError):
        search_web(
            "Python",
            max_results=max_results,
        )

    mock_client.search.assert_not_called()


@pytest.mark.unit
def test_search_timeout(mock_client):

    mock_client.search.side_effect = TimeoutError(
        "Request timed out"
    )

    with pytest.raises(
        WebSearchError,
        match="timed out",
    ):
        search_web("Python")


@pytest.mark.unit
def test_provider_failure_sanitised(mock_client):

    mock_client.search.side_effect = RuntimeError(
        "Sensitive credential: test-tavily-key"
    )

    with pytest.raises(WebSearchError) as exc:

        search_web("Python")

    assert "RuntimeError" in str(exc.value)

    assert "test-tavily-key" not in str(exc.value)


@pytest.mark.unit
@pytest.mark.parametrize(
    "response",
    [
        None,
        {},
        {"results": "invalid"},
    ],
)
def test_invalid_api_response(
    mock_client,
    response,
):

    mock_client.search.return_value = response

    with pytest.raises(WebSearchError):
        search_web("Python")


@pytest.mark.unit
def test_empty_search_results(mock_client):

    mock_client.search.return_value = {
        "results": []
    }

    result = search_web("Unknown subject")

    assert result["status"] == "success"
    assert result["result_count"] == 0
    assert result["results"] == []


@pytest.mark.unit
def test_invalid_result_entries(mock_client):

    mock_client.search.return_value = {
        "results": [
            None,
            {"url": "not-a-url"},
            {
                "title": "Invalid source",
                "url": "ftp://example.com",
                "content": "Test",
            },
            {
                "title": "",
                "url": "https://example.com",
                "content": "Test",
            },
        ]
    }

    with pytest.raises(
        WebSearchError,
        match="no usable",
    ):
        search_web("Python")


@pytest.mark.unit
def test_duplicate_and_long_results(mock_client):

    item = {
        "title": "x" * (MAX_TITLE_LENGTH + 100),
        "url": "https://example.com",
        "content": "y" * (MAX_CONTENT_LENGTH + 100),
        "score": 0.9,
    }

    mock_client.search.return_value = {
        "results": [item, item.copy()]
    }

    result = search_web("Python")

    assert result["result_count"] == 1

    first = result["results"][0]

    assert len(first["title"]) == MAX_TITLE_LENGTH

    assert len(first["content"]) == MAX_CONTENT_LENGTH


@pytest.mark.unit
def test_invalid_relevance_score(mock_client):

    mock_client.search.return_value["results"][0][
        "score"
    ] = float("nan")

    result = search_web("Python")

    assert result["results"][0]["score"] is None


@pytest.mark.unit
def test_injected_client(mock_client):

    injected = Mock()

    injected.search.return_value = {
        "results": []
    }

    result = search_web(
        "Python",
        client=injected,
    )

    assert result["status"] == "success"

    injected.search.assert_called_once()

    mock_client.search.assert_not_called()


@pytest.mark.unit
def test_create_search_client(
    mock_client,
    monkeypatch,
):

    constructor = Mock()

    monkeypatch.setattr(
        "src.tools.web_search.TavilyClient",
        constructor,
    )

    result = create_search_client()

    constructor.assert_called_once_with(
        api_key="test-tavily-key"
    )

    assert result is constructor.return_value


@pytest.mark.unit
def test_cached_search_client(monkeypatch):

    get_search_client.cache_clear()

    factory = Mock()

    monkeypatch.setattr(
        "src.tools.web_search.create_search_client",
        factory,
    )

    try:
        first = get_search_client()
        second = get_search_client()

        assert first is second

        factory.assert_called_once()

    finally:
        get_search_client.cache_clear()


@pytest.mark.integration
def test_web_search_tool_success(mock_client):

    result = web_search.invoke({
        "query": "Python documentation",
        "max_results": 2,
    })

    assert web_search.name == "web_search"

    assert result["status"] == "success"

    assert result["result_count"] == 2


@pytest.mark.integration
def test_web_search_tool_error(mock_client):

    result = web_search.invoke({
        "query": "",
    })

    assert result["status"] == "error"

    assert "empty" in result["error"]

    mock_client.search.assert_not_called()
