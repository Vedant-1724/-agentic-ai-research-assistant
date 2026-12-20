"""Network-free tests; external model and Chroma are replaced by test doubles."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
import re

import numpy as np
import pytest

from src.rag.chunking import chunk_documents
from src.rag.corpus import Document
from src.rag.constants import COLLECTION_NAME, CORPUS_FILENAME, EMBEDDING_MODEL, PROJECT_ROOT
from src.rag.embeddings import DIMENSION, EmbeddingError, embed_texts, validate_vectors
from src.rag.ingestion import prepare_index, smoke_query
from src.rag.vector_store import (VectorStoreError, chunk_metadata, index_metadata,
                                  open_collection, missing_chunks, write_missing, require_complete)

pytestmark = pytest.mark.unit


class Tokenizer:
    is_fast = True

    def __call__(self, text, *, add_special_tokens=False, truncation=False, return_offsets_mapping=False):
        words = list(re.finditer(r"\S+", text))
        out = {"input_ids": list(range(len(words) + 2 * add_special_tokens))}
        if return_offsets_mapping:
            out["offset_mapping"] = [w.span() for w in words]
        return out


def vectors(n):
    result = np.zeros((n, DIMENSION), dtype=np.float32)
    result[:, 0] = 1
    return result


@pytest.fixture
def model():
    return SimpleNamespace(tokenizer=Tokenizer(), max_seq_length=256,
                           get_embedding_dimension=lambda: DIMENSION,
                           encode=Mock(side_effect=lambda texts, **kwargs: vectors(len(texts))))


@pytest.fixture
def chunks():
    docs = [Document(f"doc{i}", "Title", "topic", f"Text {i}", "https://example.com") for i in range(3)]
    return chunk_documents(docs, Tokenizer())


class Collection:
    name = COLLECTION_NAME

    def __init__(self, metadata):
        self.metadata = metadata
        self.records = {}

    def count(self):
        return len(self.records)

    def get(self, *, include):
        return {"ids": list(self.records), "documents": [r[0] for r in self.records.values()],
                "metadatas": [r[1] for r in self.records.values()],
                "embeddings": [r[2] for r in self.records.values()]}

    def upsert(self, *, ids, documents, embeddings, metadatas):
        for key, doc, vector, meta in zip(ids, documents, embeddings, metadatas):
            self.records[key] = (doc, meta, vector)


@pytest.fixture
def metadata(chunks):
    return index_metadata(chunks, chunk_size=220, overlap=40)


@pytest.fixture
def collection(metadata):
    return Collection(metadata)


def test_embed(model):
    result = embed_texts(["hello", "world"], model=model)
    assert result.shape == (2, DIMENSION)
    assert result.dtype == np.float32
    assert model.encode.call_args.kwargs["normalize_embeddings"] is True


@pytest.mark.parametrize("texts", [[], "not a list", [""], [" "], [1], ["a " * 255]])
def test_invalid_input(model, texts):
    with pytest.raises(EmbeddingError):
        embed_texts(texts, model=model)
    model.encode.assert_not_called()


@pytest.mark.parametrize("array", [np.ones((1, 5)), np.zeros((1, DIMENSION)),
                                   np.full((1, DIMENSION), np.nan), np.full((1, DIMENSION), np.inf)])
def test_bad_vectors(array):
    with pytest.raises(EmbeddingError):
        validate_vectors(array, 1)


def test_bad_dimension(model):
    model.get_embedding_dimension = lambda: 8
    with pytest.raises(EmbeddingError, match="dimension"):
        embed_texts(["hello"], model=model)


def test_bad_sequence_length(model):
    model.max_seq_length = 512
    with pytest.raises(EmbeddingError, match="sequence"):
        embed_texts(["hello"], model=model)


def test_metadata_stable(chunks, metadata):
    assert index_metadata(list(reversed(chunks)), chunk_size=220, overlap=40) == metadata
    assert len(metadata["fingerprint"]) == 64
    assert metadata["metric"] == "cosine"


def test_metadata_change(chunks, metadata):
    changed = [replace(chunks[0], title="Different"), *chunks[1:]]
    assert index_metadata(changed, chunk_size=220, overlap=40) != metadata
    assert index_metadata(chunks, chunk_size=220, overlap=30) != metadata


@pytest.mark.parametrize("mode", ["empty", "duplicate"])
def test_invalid_metadata(chunks, mode):
    with pytest.raises(VectorStoreError):
        index_metadata([] if mode == "empty" else [chunks[0], chunks[0]], chunk_size=220, overlap=40)


def test_create_collection(metadata, collection):
    client = Mock()
    client.list_collections.return_value = []
    client.create_collection.return_value = collection
    assert open_collection(client, metadata, create=True) is collection
    client.create_collection.assert_called_once_with(name=COLLECTION_NAME, embedding_function=None,
        metadata=metadata, configuration={"hnsw": {"space": "cosine"}})


def test_existing_collection(metadata, collection):
    client = Mock()
    client.list_collections.return_value = [SimpleNamespace(name=COLLECTION_NAME)]
    client.get_collection.return_value = collection
    assert open_collection(client, metadata) is collection
    client.create_collection.assert_not_called()


def test_missing_collection(metadata):
    client = Mock()
    client.list_collections.return_value = []
    with pytest.raises(VectorStoreError, match="missing"):
        open_collection(client, metadata)
    client.create_collection.assert_not_called()


def test_stale_collection(metadata, collection):
    client = Mock()
    client.list_collections.return_value = [COLLECTION_NAME]
    client.get_collection.return_value = collection
    with pytest.raises(VectorStoreError, match="fingerprint"):
        open_collection(client, {**metadata, "fingerprint": "different"}, create=True)
    client.create_collection.assert_not_called()


def test_idempotent(collection, chunks):
    embed = Mock(side_effect=lambda texts: vectors(len(texts)))
    assert write_missing(collection, chunks, embed=embed) == len(chunks)
    assert write_missing(collection, chunks, embed=embed) == 0
    embed.assert_called_once()
    require_complete(collection, chunks)


def test_resume(collection, chunks):
    first = chunks[0]
    collection.upsert(ids=[first.chunk_id], documents=[first.text], embeddings=vectors(1).tolist(),
                      metadatas=[chunk_metadata(first)])
    assert len(missing_chunks(collection, chunks)) == 2
    assert write_missing(collection, chunks, embed=lambda texts: vectors(len(texts))) == 2
    assert collection.count() == 3


def test_incomplete(collection, chunks):
    with pytest.raises(VectorStoreError, match="incomplete"):
        require_complete(collection, chunks)


def test_unexpected_id(collection, chunks):
    collection.records["other"] = ("wrong", {}, vectors(1)[0])
    with pytest.raises(VectorStoreError, match="IDs"):
        write_missing(collection, chunks, embed=Mock())


def test_corrupted_record(collection, chunks):
    first = chunks[0]
    collection.records[first.chunk_id] = ("wrong", chunk_metadata(first), vectors(1)[0])
    with pytest.raises(VectorStoreError, match="record mismatch"):
        require_complete(collection, chunks)


def test_reject_bad_embedding_before_insert(collection, chunks):
    with pytest.raises(EmbeddingError):
        write_missing(collection, chunks, embed=lambda texts: np.zeros((len(texts), DIMENSION)))
    assert collection.count() == 0


def test_prepare_index(model):
    settings = SimpleNamespace(embedding_model=EMBEDDING_MODEL, embedding_dimension=DIMENSION,
                               chunk_size=220, chunk_overlap=40,
                               documents_dir=PROJECT_ROOT / "data" / "documents")
    docs, chunks, metadata = prepare_index(settings, model)
    assert len(docs) == 16
    assert metadata["expected_count"] == len(chunks)
    assert all(c.token_count <= 220 for c in chunks)


def test_wrong_settings(model):
    settings = SimpleNamespace(embedding_model="wrong")
    with pytest.raises(VectorStoreError, match="Settings"):
        prepare_index(settings, model)


def test_smoke(model, chunks):
    collection = Mock()
    collection.query.return_value = {"ids": [[chunks[0].chunk_id]], "distances": [[0.0]]}
    assert smoke_query(collection, chunks, model)["rank"] == 1


def test_smoke_failure(model, chunks):
    collection = Mock()
    collection.query.return_value = {"ids": [["other"]], "distances": [[0.2]]}
    with pytest.raises(VectorStoreError, match="smoke"):
        smoke_query(collection, chunks, model)
