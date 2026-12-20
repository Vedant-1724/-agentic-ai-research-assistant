"""Local Stage 6B smoke check using the already downloaded embedding model."""
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import hashlib

from src.rag.constants import (CORPUS_FILENAME, CORPUS_VERSION, EMBEDDING_MODEL,
                               EMBEDDING_REVISION, EMBEDDING_MAX_LENGTH, CHUNKING_VERSION)
from src.rag.corpus import load_documents
from src.rag.chunking import chunk_documents


def main() -> None:
    from sentence_transformers import SentenceTransformer
    from src.config import get_settings
    settings = get_settings()
    if settings.embedding_model != EMBEDDING_MODEL:
        raise RuntimeError("Configured embedding model differs from verified model.")
    if settings.chunk_size != 220 or settings.chunk_overlap != 40:
        raise RuntimeError("Chunk settings differ from the verified Stage 6A configuration.")
    path = settings.documents_dir / CORPUS_FILENAME
    docs = load_documents(path)
    model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION,
                                device="cpu", local_files_only=True,
                                trust_remote_code=False,
                                model_kwargs={"use_safetensors": True})
    tokenizer = model.tokenizer
    special = tokenizer.num_special_tokens_to_add(pair=False)
    if model.max_seq_length != EMBEDDING_MAX_LENGTH or settings.chunk_size + special > model.max_seq_length:
        raise RuntimeError("Unexpected model sequence length or unsafe chunk size.")
    if model.get_embedding_dimension() != settings.embedding_dimension:
        raise RuntimeError("Embedding dimension mismatch.")
    chunks = chunk_documents(docs, tokenizer, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    if not chunks:
        raise RuntimeError("No chunks produced.")
    # Validate every resulting chunk using the same tokenizer, including special tokens.
    by_doc = {doc.document_id: doc for doc in docs}
    for chunk in chunks:
        if by_doc[chunk.document_id].text[chunk.char_start:chunk.char_end] != chunk.text:
            raise RuntimeError("Chunk text does not match document offsets.")
        actual = len(tokenizer(chunk.text, add_special_tokens=True, truncation=False)["input_ids"])
        if actual > model.max_seq_length or actual - special != chunk.token_count:
            raise RuntimeError("Chunk token count mismatch.")
    # Verify original token coverage and deterministic IDs with a second preparation.
    for doc in docs:
        windows = [c for c in chunks if c.document_id == doc.document_id]
        total = len(tokenizer(doc.text, add_special_tokens=False, truncation=False)["input_ids"])
        if windows[0].token_start != 0 or windows[-1].token_end != total:
            raise RuntimeError(f"Incomplete token coverage: {doc.document_id}")
        if any(b.token_start > a.token_end for a, b in zip(windows, windows[1:])):
            raise RuntimeError(f"Token gap: {doc.document_id}")
    repeated = chunk_documents(docs, tokenizer, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    if chunks != repeated:
        raise RuntimeError("Chunking is not deterministic.")
    summary = {
        "corpus_version": CORPUS_VERSION,
        "corpus_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model": EMBEDDING_MODEL, "model_revision": EMBEDDING_REVISION,
        "chunking_version": CHUNKING_VERSION, "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap, "document_count": len(docs),
        "chunk_count": len(chunks), "min_tokens": min(c.token_count for c in chunks),
        "max_tokens": max(c.token_count for c in chunks),
        "mean_tokens": round(sum(c.token_count for c in chunks) / len(chunks), 2),
        "chunks_by_document": dict(Counter(c.document_id for c in chunks)),
    }
    out = Path(settings.logs_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stage06b-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "stage06b-chunks.json").write_text(json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Token budgets, document offsets, coverage, and deterministic IDs: PASSED")
    print("Stage 6B corpus preparation: PASSED")


if __name__ == "__main__":
    main()
