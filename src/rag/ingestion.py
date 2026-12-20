"""Build and verify the curated knowledge index from original source documents."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from src.rag.constants import CORPUS_FILENAME, EMBEDDING_MODEL, COLLECTION_NAME
from src.rag.corpus import load_documents
from src.rag.chunking import chunk_documents
from src.rag.embeddings import DIMENSION, embed_texts, load_embedding_model, validate_model
from src.rag.vector_store import (VectorStoreError, create_client, index_metadata,
                                  open_collection, require_complete, write_missing)


def prepare_index(settings, model):
    """Recompute chunks from the tracked source, not the ignored Stage 6B artifacts."""
    if (settings.embedding_model != EMBEDDING_MODEL or settings.embedding_dimension != DIMENSION
            or settings.chunk_size != 220 or settings.chunk_overlap != 40):
        raise VectorStoreError("Settings differ from the verified Stage 6 configuration.")
    validate_model(model)
    docs = load_documents(Path(settings.documents_dir) / CORPUS_FILENAME)
    chunks = chunk_documents(docs, model.tokenizer, chunk_size=settings.chunk_size,
                             overlap=settings.chunk_overlap)
    metadata = index_metadata(chunks, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
    return docs, chunks, metadata


def smoke_query(collection, chunks, model):
    # Exact passage is an integration sanity check, not a retrieval benchmark.
    sample = chunks[0]
    vector = embed_texts([sample.text], model=model)
    result = collection.query(query_embeddings=vector.tolist(), n_results=min(3, len(chunks)),
                              include=["distances", "metadatas"])
    ids, distances = result["ids"][0], result["distances"][0]
    import math
    if (not ids or len(ids) != len(distances) or not all(math.isfinite(d) for d in distances)
            or sample.chunk_id not in ids or abs(distances[ids.index(sample.chunk_id)]) > 1e-3):
        raise VectorStoreError("Exact-passage retrieval smoke check failed.")
    return {"expected_id": sample.chunk_id, "rank": ids.index(sample.chunk_id) + 1,
            "distance": float(distances[ids.index(sample.chunk_id)])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--verify-only", action="store_true", help="Check existing index without inserting records.")
    args = parser.parse_args()
    from src.config import get_settings
    settings = get_settings()
    start = perf_counter()
    model = load_embedding_model(args.device)
    docs, chunks, metadata = prepare_index(settings, model)
    if args.verify_only and not (Path(settings.chroma_db_dir) / "chroma.sqlite3").is_file():
        raise VectorStoreError("Persistent database not found. Run ingestion first.")
    client = create_client(settings.chroma_db_dir)
    collection = open_collection(client, metadata, create=not args.verify_only)
    if args.verify_only:
        require_complete(collection, chunks)
        inserted = 0
    else:
        inserted = write_missing(collection, chunks, embed=lambda texts: embed_texts(texts, model=model))
    smoke = smoke_query(collection, chunks, model)
    summary = {"collection": COLLECTION_NAME, "device": str(model.device),
               "document_count": len(docs), "chunk_count": len(chunks),
               "indexed_count": collection.count(), "new_records": inserted,
               "verify_only": args.verify_only, "elapsed_seconds": round(perf_counter()-start, 3),
               "index_metadata": metadata, "exact_passage_smoke": smoke}
    out = Path(settings.logs_dir)
    out.mkdir(parents=True, exist_ok=True)
    filename = "stage06c-verification.json" if args.verify_only else "stage06c-ingestion.json"
    target = out / filename
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(target)
    print(json.dumps(summary, indent=2))
    print("Stage 6C index verification: PASSED")


if __name__ == "__main__":
    main()
