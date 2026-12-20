"""Pinned, local MiniLM embeddings shared by indexing and retrieval."""
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from src.rag.constants import (BATCH_SIZE, EMBEDDING_MODEL, EMBEDDING_REVISION,
                               EMBEDDING_MAX_LENGTH)

DIMENSION = 384


class EmbeddingError(RuntimeError):
    """Invalid model configuration, input or embedding output."""


@lru_cache(maxsize=2)
def load_embedding_model(device: str = "auto") -> Any:
    if device not in {"auto", "cuda", "cpu"}:
        raise EmbeddingError("Expected auto, cuda or cpu device.")
    import torch
    from sentence_transformers import SentenceTransformer
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise EmbeddingError("CUDA requested but unavailable; select CPU explicitly.")
    model = SentenceTransformer(
        EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device=device,
        local_files_only=True, trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    validate_model(model)
    return model


def validate_model(model: Any) -> None:
    if model.get_embedding_dimension() != DIMENSION:
        raise EmbeddingError("Embedding dimension mismatch.")
    if model.max_seq_length != EMBEDDING_MAX_LENGTH:
        raise EmbeddingError("Model sequence length mismatch.")
    if not getattr(model.tokenizer, "is_fast", False):
        raise EmbeddingError("Expected a fast model tokenizer.")


def validate_vectors(vectors: Any, count: int) -> np.ndarray:
    try:
        array = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EmbeddingError("Invalid embedding values.") from exc
    if array.shape != (count, DIMENSION):
        raise EmbeddingError(f"Expected embedding shape ({count}, {DIMENSION}).")
    if not np.isfinite(array).all():
        raise EmbeddingError("Non-finite embedding values.")
    if not np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=1e-4, rtol=0):
        raise EmbeddingError("Embeddings must have unit norm.")
    return array


def embed_texts(texts: Sequence[str], *, model: Any = None) -> np.ndarray:
    """Encode nonempty text without silent truncation; never call an LLM API."""
    if isinstance(texts, (str, bytes)) or not texts:
        raise EmbeddingError("Expected a nonempty sequence of texts.")
    active = model if model is not None else load_embedding_model()
    validate_model(active)
    for text in texts:
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError("Embedding input must be nonempty text.")
        ids = active.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
        if len(ids) > active.max_seq_length:
            raise EmbeddingError("Input exceeds the model token limit.")
    vectors = active.encode(list(texts), batch_size=BATCH_SIZE, precision="float32",
                            convert_to_numpy=True, normalize_embeddings=True,
                            show_progress_bar=False)
    return validate_vectors(vectors, len(texts))
