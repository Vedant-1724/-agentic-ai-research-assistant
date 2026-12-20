"""Offline retriever checks: no network, GPU, or production database required."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
import json

import numpy as np
import pytest

from src.rag import retrieval as r
from src.rag.chunking import Chunk
from src.rag.embeddings import EmbeddingError
from src.rag.vector_store import VectorStoreError, chunk_metadata

pytestmark = pytest.mark.unit


@pytest.fixture
def context(monkeypatch):
    chunks = [Chunk(f"chunk-{i}", f"doc-{i}", f"Title {i}", "ml",
                    "https://example.com", "curated_note", f"Content {i}",
                    2, 0, 0, 2, 0, 9, "hash") for i in range(3)]
    collection = Mock()
    collection.count.return_value = 3
    def query(**kwargs):
        n = kwargs["n_results"]
        return {"ids": [[c.chunk_id for c in chunks[:n]]],
                "documents": [[c.text for c in chunks[:n]]],
                "metadatas": [[chunk_metadata(c) for c in chunks[:n]]],
                "distances": [[0.2, 0.6, 0.8][:n]]}
    collection.query.side_effect = query
    model = Mock()
    active = r.Retriever(model, collection, {c.chunk_id: c for c in chunks}, 3)
    vector = np.zeros((1, 384), dtype=np.float32)
    vector[0, 0] = 1
    embed = Mock(return_value=vector)
    monkeypatch.setattr(r, "embed_texts", embed)
    factory = Mock(return_value=active)
    monkeypatch.setattr(r, "get_retriever", factory)
    return SimpleNamespace(active=active, collection=collection, chunks=chunks,
                           embed=embed, factory=factory, query=query)


def test_success(context):
    result = r.search_documents("  F1 score  ")
    assert result["status"] == "success"
    assert result["query"] == "F1 score"
    assert result["requested_top_k"] == 3
    assert result["result_count"] == 2
    first = result["results"][0]
    assert first["rank"] == 1 and first["citation_id"] == "KB:chunk-0"
    assert first["source_type"] == "curated_note"
    assert first["source_url_role"] == "further_reading"
    assert first["content"] == "Content 0"
    assert first["similarity"] == pytest.approx(0.8)
    json.dumps(result, allow_nan=False)
    context.embed.assert_called_once_with(["F1 score"], model=context.active.model)
    assert context.collection.query.call_args.kwargs["include"] == ["documents", "metadatas", "distances"]


@pytest.mark.parametrize("query", ["", "   ", None, 123, "x" * 1001])
def test_invalid_query(context, query):
    with pytest.raises(r.RetrievalError):
        r.search_documents(query)
    context.factory.assert_not_called()
    context.embed.assert_not_called()


@pytest.mark.parametrize("k", [0, -1, 21, True, 1.5, "3"])
def test_invalid_k(context, k):
    with pytest.raises(r.RetrievalError):
        r.search_documents("query", k)
    context.factory.assert_not_called()


@pytest.mark.parametrize("k,expected", [(1, 1), (2, 2), (20, 3)])
def test_top_k(context, k, expected):
    r.search_documents("query", k)
    assert context.collection.query.call_args.kwargs["n_results"] == expected


def test_config_default(context):
    active = replace(context.active, default_top_k=1)
    result = r.search_documents("query", retriever=active)
    assert result["requested_top_k"] == 1
    context.factory.assert_not_called()


def result_with(context, **changes):
    response = context.query(n_results=3)
    response.update(changes)
    context.collection.query.side_effect = None
    context.collection.query.return_value = response


def test_no_relevant_results(context):
    result_with(context, distances=[[0.7, 0.9, 1.1]])
    result = r.search_documents("unrelated")
    assert result["status"] == "success" and result["results"] == []
    assert result["result_count"] == 0


def test_threshold_and_sorting(context):
    result_with(context, distances=[[0.65, 0.1, 0.65001]])
    result = r.search_documents("query")
    assert [x["chunk_id"] for x in result["results"]] == ["chunk-1", "chunk-0"]
    assert [x["rank"] for x in result["results"]] == [1, 2]


def test_float_roundoff(context):
    result_with(context, distances=[[-1e-7, 0.4, 2.000001]])
    assert r.search_documents("query")["results"][0]["distance"] == 0


@pytest.mark.parametrize("distance", [float("nan"), float("inf"), -0.1, 2.1, "0.2", True])
def test_invalid_distance(context, distance):
    result_with(context, distances=[[distance, 0.4, 0.5]])
    with pytest.raises(r.RetrievalError, match="distance"):
        r.search_documents("query")


@pytest.mark.parametrize("changes", [
    {"ids": None}, {"distances": [0.1]}, {"documents": [["one"]]},
    {"ids": [["chunk-0", "chunk-0", "chunk-2"]]},
    {"ids": [["unknown", "chunk-1", "chunk-2"]]},
    {"documents": [["corrupt", "Content 1", "Content 2"]]},
    {"metadatas": [[{}, {}, {}]]},
])
def test_invalid_results(context, changes):
    result_with(context, **changes)
    with pytest.raises(r.RetrievalError):
        r.search_documents("query")


def test_invalid_response(context):
    context.collection.query.side_effect = None
    context.collection.query.return_value = None
    with pytest.raises(r.RetrievalError, match="response"):
        r.search_documents("query")


def test_incomplete_index(context):
    context.collection.count.return_value = 2
    with pytest.raises(r.RetrievalError, match="incomplete"):
        r.search_documents("query")
    context.embed.assert_not_called()


def test_token_limit(context):
    context.embed.side_effect = EmbeddingError("Input exceeds the model token limit.")
    with pytest.raises(r.RetrievalError, match="token limit"):
        r.search_documents("query")
    context.collection.query.assert_not_called()


def test_embedding_error(context):
    context.embed.side_effect = EmbeddingError("private-path")
    with pytest.raises(r.RetrievalError, match="embedding failed") as exc:
        r.search_documents("query")
    assert "private-path" not in str(exc.value)


def test_provider_error(context):
    context.collection.query.side_effect = RuntimeError("private-path")
    with pytest.raises(r.RetrievalError, match="RuntimeError") as exc:
        r.search_documents("query")
    assert "private-path" not in str(exc.value)


@pytest.fixture
def builder(monkeypatch, tmp_path, context):
    settings = SimpleNamespace(chroma_db_dir=tmp_path, retrieval_top_k=3)
    model = Mock(return_value=context.active.model)
    prepare = Mock(return_value=([], context.chunks, {"fingerprint": "verified"}))
    client = Mock()
    open_db = Mock(return_value=context.collection)
    complete = Mock()
    for name, value in [("load_embedding_model", model), ("prepare_index", prepare),
                        ("create_client", client), ("open_collection", open_db),
                        ("require_complete", complete)]:
        monkeypatch.setattr(r, name, value)
    return SimpleNamespace(settings=settings, model=model, prepare=prepare, client=client,
                           open_db=open_db, complete=complete, path=tmp_path / "chroma.sqlite3")


def test_missing_database(builder):
    with pytest.raises(r.RetrievalError, match="index missing"):
        r.build_retriever(builder.settings)
    builder.model.assert_not_called()
    builder.client.assert_not_called()


def test_build_read_only(builder, context):
    builder.path.touch()
    active = r.build_retriever(builder.settings, device="cuda")
    builder.model.assert_called_once_with("cuda")
    builder.open_db.assert_called_once_with(builder.client.return_value,
                                           {"fingerprint": "verified"}, create=False)
    builder.complete.assert_called_once_with(context.collection, context.chunks)
    assert active.collection is context.collection


def test_stale_database(builder):
    builder.path.touch()
    builder.open_db.side_effect = VectorStoreError("fingerprint")
    with pytest.raises(r.RetrievalError, match="incompatible"):
        r.build_retriever(builder.settings)


def test_initialization_error(builder):
    builder.path.touch()
    builder.model.side_effect = RuntimeError("private-path")
    with pytest.raises(r.RetrievalError, match="initialization failed") as exc:
        r.build_retriever(builder.settings)
    assert "private-path" not in str(exc.value)


def test_cached_retriever(monkeypatch):
    import sys
    settings = object()
    monkeypatch.setitem(sys.modules, "src.config", SimpleNamespace(get_settings=lambda: settings))
    factory = Mock()
    monkeypatch.setattr(r, "build_retriever", factory)
    r.get_retriever.cache_clear()
    try:
        assert r.get_retriever() is r.get_retriever()
        factory.assert_called_once_with(settings)
    finally:
        r.get_retriever.cache_clear()
