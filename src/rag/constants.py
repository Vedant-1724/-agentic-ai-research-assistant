"""Stable knowledge-base identifiers shared by ingestion and retrieval."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_FILENAME = "technical_corpus.json"
CORPUS_VERSION = "1.0.0"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_MAX_LENGTH = 256
COLLECTION_NAME = "techmentor_knowledge_v1"
CHUNKING_VERSION = "offset-window-v1"
BATCH_SIZE = 32
