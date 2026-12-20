"""Token-aware chunking with traceable character offsets and stable IDs."""
from dataclasses import dataclass
import hashlib
from typing import Any, Iterable

from src.rag.constants import CHUNKING_VERSION
from src.rag.corpus import Document


class ChunkingError(ValueError):
    """Raised if text cannot be safely chunked with the selected tokenizer."""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    title: str
    topic: str
    source_url: str
    source_type: str
    text: str
    token_count: int
    chunk_index: int
    token_start: int
    token_end: int  # Exclusive, in the original document tokenization.
    char_start: int
    char_end: int   # Exclusive, in the cleaned document.
    document_hash: str


def _validate_limits(chunk_size: int, overlap: int) -> None:
    if (type(chunk_size) is not int or type(overlap) is not int
            or not 0 <= overlap < chunk_size):
        raise ChunkingError("Require integers with 0 <= overlap < chunk_size.")


def _tokens(tokenizer: Any, text: str, *, offsets: bool = False) -> Any:
    return tokenizer(text, add_special_tokens=False, truncation=False,
                     return_offsets_mapping=offsets)


def chunk_document(document: Document, tokenizer: Any, *, chunk_size: int = 220,
                   overlap: int = 40) -> list[Chunk]:
    """Preserve original text slices; verify the re-tokenized size of every chunk."""
    _validate_limits(chunk_size, overlap)
    if not getattr(tokenizer, "is_fast", False):
        raise ChunkingError("A fast tokenizer with offset mapping is required.")
    encoded = _tokens(tokenizer, document.text, offsets=True)
    offsets = encoded["offset_mapping"]
    n = len(encoded["input_ids"])
    if not n or len(offsets) != n:
        raise ChunkingError(f"Missing token offsets: {document.document_id}")
    if any(not 0 <= a < b <= len(document.text) for a, b in offsets):
        raise ChunkingError(f"Invalid token offsets: {document.document_id}")
    if any(a < previous_a or b < previous_b for (previous_a, previous_b), (a, b)
           in zip(offsets, offsets[1:])):
        raise ChunkingError(f"Nonmonotonic token offsets: {document.document_id}")
    chunks = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        # Avoid ending in a split word when possible. Do not sacrifice progress.
        while end < n and end > start + overlap + 1:
            left = offsets[end - 1][1]
            right = offsets[end][0]
            if left != right or not (document.text[left - 1].isalnum()
                                      and document.text[right].isalnum()):
                break
            end -= 1
        # Cutting at subword boundaries can alter tokenization. Check actual size.
        while end > start:
            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]
            text = document.text[char_start:char_end]
            actual = len(_tokens(tokenizer, text)["input_ids"])
            if 0 < actual <= chunk_size:
                break
            end -= 1
        else:
            raise ChunkingError(f"Cannot fit token window: {document.document_id}")
        identity = (f"{CHUNKING_VERSION}|{document.document_id}|{document.content_hash}|"
                    f"{chunk_size}|{overlap}|{start}|{end}|{char_start}|{char_end}")
        chunk_id = f"{document.document_id}-{hashlib.sha256(identity.encode()).hexdigest()[:24]}"
        chunks.append(Chunk(chunk_id, document.document_id, document.title, document.topic,
                            document.source_url, document.source_type, text, actual,
                            len(chunks), start, end, char_start, char_end, document.content_hash))
        if end == n:
            break
        # Exact overlap in original tokens unless a very short window requires progress.
        start = max(start + 1, end - overlap)
    return chunks


def chunk_documents(documents: Iterable[Document], tokenizer: Any, *,
                    chunk_size: int = 220, overlap: int = 40) -> list[Chunk]:
    _validate_limits(chunk_size, overlap)
    chunks = [chunk for doc in documents for chunk in chunk_document(
        doc, tokenizer, chunk_size=chunk_size, overlap=overlap)]
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ChunkingError("Duplicate chunk IDs.")
    return chunks
