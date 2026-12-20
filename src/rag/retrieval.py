"""Read-only retrieval from the verified Stage 6 knowledge index."""
from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Real
from pathlib import Path
from typing import Any

from src.rag.chunking import Chunk
from src.rag.constants import COLLECTION_NAME
from src.rag.embeddings import EmbeddingError, embed_texts, load_embedding_model
from src.rag.ingestion import prepare_index
from src.rag.vector_store import (
    VectorStoreError, chunk_metadata, create_client, open_collection, require_complete,
)

MAX_QUERY_LENGTH = 1000
MAX_TOP_K = 20
MAX_COSINE_DISTANCE = 0.65  # Preliminary heuristic, not a calibrated confidence score.
DISTANCE_TOLERANCE = 1e-5


class RetrievalError(RuntimeError):
    """Controlled retrieval failure; no provider or local path details exposed."""


@dataclass(frozen=True)
class Retriever:
    model: Any
    collection: Any
    chunks: dict[str, Chunk]
    default_top_k: int


def _validate_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise RetrievalError("Query must be nonempty text.")
    query = query.strip()
    if len(query) > MAX_QUERY_LENGTH:
        raise RetrievalError("Query exceeds the character limit.")
    return query


def _validate_top_k(top_k: int) -> int:
    if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
        raise RetrievalError(f"top_k must be an integer between 1 and {MAX_TOP_K}.")
    return top_k


def build_retriever(settings: Any, *, device: str = "auto") -> Retriever:
    """Validate the tracked corpus and existing collection once; never create an index."""
    default_top_k = _validate_top_k(settings.retrieval_top_k)
    if not (Path(settings.chroma_db_dir) / "chroma.sqlite3").is_file():
        raise RetrievalError("Knowledge index missing. Run python -m src.rag.ingestion first.")
    try:
        model = load_embedding_model(device)
        _, chunks, metadata = prepare_index(settings, model)
        client = create_client(settings.chroma_db_dir)
        collection = open_collection(client, metadata, create=False)
        require_complete(collection, chunks)
    except VectorStoreError:
        raise RetrievalError("Knowledge index missing, incomplete or incompatible. Verify ingestion before retrying.") from None
    except Exception as exc:
        raise RetrievalError(f"Retriever initialization failed: {type(exc).__name__}.") from None
    return Retriever(model, collection, {c.chunk_id: c for c in chunks}, default_top_k)


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Reuse the initialized model and collection for this process."""
    from src.config import get_settings
    return build_retriever(get_settings())


def _normalise_results(response: Any, expected: dict[str, Chunk], limit: int) -> list[dict[str, Any]]:
    """Reject malformed or inconsistent query results and keep relevant evidence."""
    if not isinstance(response, dict):
        raise RetrievalError("Invalid vector search response.")
    rows = []
    for field in ("ids", "documents", "metadatas", "distances"):
        value = response.get(field)
        if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], list):
            raise RetrievalError("Invalid vector search response fields.")
        rows.append(value[0])
    if any(len(row) != limit for row in rows):
        raise RetrievalError("Unexpected number of vector search results.")
    seen = set()
    evidence = []
    for chunk_id, text, meta, raw_distance in zip(*rows):
        if not isinstance(chunk_id, str) or chunk_id in seen or chunk_id not in expected:
            raise RetrievalError("Unexpected or duplicate retrieved chunk ID.")
        seen.add(chunk_id)
        chunk = expected[chunk_id]
        if text != chunk.text or meta != chunk_metadata(chunk):
            raise RetrievalError("Retrieved record differs from the validated corpus.")
        if isinstance(raw_distance, bool) or not isinstance(raw_distance, Real):
            raise RetrievalError("Invalid cosine distance.")
        distance = float(raw_distance)
        if not math.isfinite(distance) or not -DISTANCE_TOLERANCE <= distance <= 2 + DISTANCE_TOLERANCE:
            raise RetrievalError("Invalid cosine distance.")
        distance = min(2.0, max(0.0, distance))
        if distance <= MAX_COSINE_DISTANCE:
            evidence.append({
                "chunk_id": chunk_id,
                "citation_id": f"KB:{chunk_id}",
                "document_id": chunk.document_id,
                "title": chunk.title,
                "topic": chunk.topic,
                "source_type": chunk.source_type,
                "source_url": chunk.source_url,
                "source_url_role": "further_reading",
                "content": chunk.text,
                "chunk_index": chunk.chunk_index,
                "token_count": chunk.token_count,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "distance": distance,
                "similarity": 1.0 - distance,
            })
    evidence.sort(key=lambda item: (item["distance"], item["chunk_id"]))
    for rank, item in enumerate(evidence, start=1):
        item["rank"] = rank
    return evidence


def search_documents(query: str, top_k: int | None = None, *, retriever: Retriever | None = None) -> dict[str, Any]:
    """Search validated local notes; zero relevant results is a successful search."""
    query = _validate_query(query)
    if top_k is not None:
        _validate_top_k(top_k)
    try:
        active = retriever if retriever is not None else get_retriever()
        requested = _validate_top_k(active.default_top_k if top_k is None else top_k)
        count = active.collection.count()
        if count != len(active.chunks) or count <= 0:
            raise RetrievalError("Knowledge index changed or is incomplete. Restart after verifying ingestion.")
        limit = min(requested, count)
        vector = embed_texts([query], model=active.model)
        response = active.collection.query(query_embeddings=vector.tolist(), n_results=limit,
                                           include=["documents", "metadatas", "distances"])
        evidence = _normalise_results(response, active.chunks, limit)
    except RetrievalError:
        raise
    except EmbeddingError as exc:
        # Only return an explicitly recognized validation message, never arbitrary exception text.
        if str(exc) == "Input exceeds the model token limit.":
            raise RetrievalError("Query exceeds the embedding model token limit.") from None
        raise RetrievalError("Query embedding failed.") from None
    except Exception as exc:
        raise RetrievalError(f"Document retrieval failed: {type(exc).__name__}.") from None
    return {
        "status": "success", "query": query, "collection": COLLECTION_NAME,
        "requested_top_k": requested, "result_count": len(evidence),
        "max_cosine_distance": MAX_COSINE_DISTANCE, "results": evidence,
        "message": ("Retrieved local curated notes." if evidence else
                    "No sufficiently similar local notes found; consider web search or acknowledge uncertainty."),
    }
