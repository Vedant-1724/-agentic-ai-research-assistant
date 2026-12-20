"""Persistent local Chroma index; fail closed on mismatched corpus/configuration."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from src.rag.chunking import Chunk
from src.rag.constants import (COLLECTION_NAME, CORPUS_VERSION, CHUNKING_VERSION,
                               EMBEDDING_MODEL, EMBEDDING_REVISION, BATCH_SIZE)
from src.rag.embeddings import DIMENSION, validate_vectors

INDEX_SCHEMA_VERSION = "1"


class VectorStoreError(RuntimeError):
    """Index is missing, incompatible, incomplete or inconsistent."""


def chunk_metadata(chunk: Chunk) -> dict[str, Any]:
    record = asdict(chunk)
    record.pop("text")
    record.pop("chunk_id")
    return record


def index_metadata(chunks: Sequence[Chunk], *, chunk_size: int, overlap: int) -> dict:
    if not chunks or len({c.chunk_id for c in chunks}) != len(chunks):
        raise VectorStoreError("Expected nonempty chunks with unique IDs.")
    metadata = {
        "schema_version": INDEX_SCHEMA_VERSION, "corpus_version": CORPUS_VERSION,
        "chunking_version": CHUNKING_VERSION, "embedding_model": EMBEDDING_MODEL,
        "embedding_revision": EMBEDDING_REVISION, "dimension": DIMENSION,
        "metric": "cosine", "normalized": True, "chunk_size": chunk_size,
        "chunk_overlap": overlap, "expected_count": len(chunks),
    }
    payload = {"metadata": metadata, "chunks": [asdict(c) for c in sorted(chunks, key=lambda c: c.chunk_id)]}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {**metadata, "fingerprint": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}


def create_client(path: Path | str) -> Any:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    return chromadb.PersistentClient(path=str(Path(path).resolve()),
                                     settings=ChromaSettings(anonymized_telemetry=False))


def open_collection(client: Any, metadata: dict, *, create: bool = False) -> Any:
    # Chroma versions may return names or Collection objects from list_collections.
    names = {entry if isinstance(entry, str) else entry.name for entry in client.list_collections()}
    if COLLECTION_NAME in names:
        collection = client.get_collection(name=COLLECTION_NAME, embedding_function=None)
    elif create:
        collection = client.create_collection(name=COLLECTION_NAME, embedding_function=None,
                                              metadata=metadata,
                                              configuration={"hnsw": {"space": "cosine"}})
    else:
        raise VectorStoreError("Knowledge index missing. Run python -m src.rag.ingestion.")
    actual = collection.metadata or {}
    if any(actual.get(k) != v for k, v in metadata.items()):
        raise VectorStoreError("Index fingerprint/configuration mismatch. Preserve the old index before rebuilding.")
    return collection


def missing_chunks(collection: Any, chunks: Sequence[Chunk]) -> list[Chunk]:
    """Verify all existing records, then return only missing records (small corpus)."""
    expected = {chunk.chunk_id: chunk for chunk in chunks}
    if len(expected) != len(chunks):
        raise VectorStoreError("Duplicate expected chunk IDs.")
    data = collection.get(include=["documents", "metadatas", "embeddings"])
    ids = data["ids"]
    if len(set(ids)) != len(ids) or len(ids) != collection.count() or not set(ids) <= set(expected):
        raise VectorStoreError("Unexpected or duplicate stored IDs.")
    if ids:
        validate_vectors(data["embeddings"], len(ids))
        docs, metas = data["documents"], data["metadatas"]
        if docs is None or metas is None or len(docs) != len(ids) or len(metas) != len(ids):
            raise VectorStoreError("Stored record fields missing.")
        for key, doc, meta in zip(ids, docs, metas):
            if doc != expected[key].text or meta != chunk_metadata(expected[key]):
                raise VectorStoreError(f"Stored record mismatch: {key}")
    stored = set(ids)
    return [c for c in chunks if c.chunk_id not in stored]


def write_missing(collection: Any, chunks: Sequence[Chunk], *, embed: Any) -> int:
    missing = missing_chunks(collection, chunks)
    for start in range(0, len(missing), BATCH_SIZE):
        batch = missing[start:start + BATCH_SIZE]
        texts = [c.text for c in batch]
        vectors = validate_vectors(embed(texts), len(batch))
        collection.upsert(ids=[c.chunk_id for c in batch], documents=texts,
                          embeddings=vectors.tolist(), metadatas=[chunk_metadata(c) for c in batch])
    if missing_chunks(collection, chunks):
        raise VectorStoreError("Index incomplete after insertion.")
    return len(missing)


def require_complete(collection: Any, chunks: Sequence[Chunk]) -> None:
    if missing_chunks(collection, chunks):
        raise VectorStoreError("Index incomplete. Re-run ingestion before retrieval.")
