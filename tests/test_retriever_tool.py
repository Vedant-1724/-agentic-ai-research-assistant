"""Actual LangChain adapter tests; no external API calls."""
from unittest.mock import Mock
import pytest

import src.tools.retriever as adapter
from src.rag.retrieval import RetrievalError

pytestmark = pytest.mark.integration


def test_tool_success(monkeypatch):
    search = Mock(return_value={"status": "success", "results": [], "result_count": 0})
    monkeypatch.setattr(adapter, "search_documents", search)
    tool = adapter.retrieve_documents
    assert tool.name == "retrieve_documents"
    assert set(tool.args) == {"query", "top_k"}
    assert tool.invoke({"query": "F1 score"}) == search.return_value
    search.assert_called_once_with("F1 score", 3)


def test_tool_error(monkeypatch):
    search = Mock(side_effect=RetrievalError("Knowledge index missing."))
    monkeypatch.setattr(adapter, "search_documents", search)
    assert adapter.retrieve_documents.invoke({"query": "test", "top_k": 2}) == {
        "status": "error", "error": "Knowledge index missing."}
    search.assert_called_once_with("test", 2)
