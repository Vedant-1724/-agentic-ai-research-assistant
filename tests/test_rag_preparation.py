"""Deterministic, network-free tests for corpus validation and chunking."""
from dataclasses import replace
import json
import re

import pytest

from src.rag.constants import CORPUS_VERSION, PROJECT_ROOT, CORPUS_FILENAME
from src.rag.corpus import CorpusError, Document, clean_text, load_documents
from src.rag.chunking import ChunkingError, chunk_document, chunk_documents

pytestmark = pytest.mark.unit


class FakeTokenizer:
    """Whitespace tokenizer double: real MiniLM compatibility is tested separately."""
    is_fast = True

    def __call__(self, text, *, add_special_tokens=False, truncation=False,
                 return_offsets_mapping=False):
        matches = list(re.finditer(r"\S+", text))
        output = {"input_ids": list(range(len(matches)))}
        if return_offsets_mapping:
            output["offset_mapping"] = [m.span() for m in matches]
        return output


@pytest.fixture
def record():
    return dict(document_id="doc_a", title="Title", topic="test", text="One two three.",
                source_url="https://example.com/docs", source_type="curated_note")


def write_corpus(tmp_path, rows, version=CORPUS_VERSION):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps({"corpus_version": version, "documents": rows}), encoding="utf-8")
    return path


@pytest.fixture
def doc():
    return Document("test_doc", "Test", "test", " ".join(f"word{i}" for i in range(30)),
                    "https://example.com")


@pytest.mark.parametrize("raw,expected", [
    ("\ufeffHello\r\nworld  \r\n", "Hello\nworld"),
    ("A\n\n\n\nB", "A\n\nB"),
    ("  x = 1\n    y = x + 2\n", "  x = 1\n    y = x + 2"),
    ("Cafe\u0301", "Caf\u00e9"),
    (" \t\n \n", ""),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_nonstring_text():
    with pytest.raises(CorpusError):
        clean_text(None)


def test_valid_corpus(tmp_path, record):
    docs = load_documents(write_corpus(tmp_path, [record, dict(record, document_id="aaa")]))
    assert [d.document_id for d in docs] == ["aaa", "doc_a"]
    assert len(docs[0].content_hash) == 64
    assert docs[0].source_type == "curated_note"


def test_invalid_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{bad", encoding="utf-8")
    with pytest.raises(CorpusError):
        load_documents(path)


def test_missing_file(tmp_path):
    with pytest.raises(CorpusError):
        load_documents(tmp_path / "missing.json")


def test_wrong_version(tmp_path, record):
    with pytest.raises(CorpusError, match="version"):
        load_documents(write_corpus(tmp_path, [record], version="2"))


def test_empty_corpus(tmp_path):
    with pytest.raises(CorpusError):
        load_documents(write_corpus(tmp_path, []))


def test_duplicate_document(tmp_path, record):
    with pytest.raises(CorpusError, match="Duplicate"):
        load_documents(write_corpus(tmp_path, [record, record]))


@pytest.mark.parametrize("field,value", [
    ("document_id", "../a"), ("title", ""), ("topic", None), ("text", "  "),
    ("source_url", "file:///local"), ("source_url", "https://user:pass@example.com"),
    ("source_url", "https://"), ("source_url", "https://bad host.com"),
    ("source_type", "official_page"),
])
def test_invalid_record(tmp_path, record, field, value):
    record[field] = value
    with pytest.raises(CorpusError):
        load_documents(write_corpus(tmp_path, [record]))


def test_versioned_project_corpus():
    docs = load_documents(PROJECT_ROOT / "data" / "documents" / CORPUS_FILENAME)
    assert len(docs) == 16
    ids = {d.document_id for d in docs}
    assert {"classification_metrics", "rag_architecture", "model_quantisation", "embeddings",
            "ai_infrastructure", "attention_transformers", "retrieval_metrics"} <= ids
    assert all(d.text and d.source_type == "curated_note" for d in docs)


def test_single_chunk(doc):
    chunks = chunk_document(doc, FakeTokenizer(), chunk_size=40, overlap=5)
    assert len(chunks) == 1
    assert chunks[0].text == doc.text
    assert chunks[0].token_count == 30


def test_overlap_and_coverage(doc):
    chunks = chunk_document(doc, FakeTokenizer(), chunk_size=10, overlap=3)
    assert [(c.token_start, c.token_end) for c in chunks] == [(0,10),(7,17),(14,24),(21,30)]
    assert all(c.token_count <= 10 for c in chunks)
    assert all(c.text == doc.text[c.char_start:c.char_end] for c in chunks)
    assert all(c.document_hash == doc.content_hash for c in chunks)
    assert all(c.source_url == doc.source_url for c in chunks)


def test_no_overlap(doc):
    chunks = chunk_document(doc, FakeTokenizer(), chunk_size=10, overlap=0)
    assert [(c.token_start, c.token_end) for c in chunks] == [(0,10),(10,20),(20,30)]


def test_deterministic_ids(doc):
    first = chunk_document(doc, FakeTokenizer(), chunk_size=10, overlap=3)
    second = chunk_document(doc, FakeTokenizer(), chunk_size=10, overlap=3)
    changed = chunk_document(replace(doc, text=doc.text + " new"), FakeTokenizer(), chunk_size=10, overlap=3)
    assert first == second
    assert {c.chunk_id for c in first}.isdisjoint(c.chunk_id for c in changed)


def test_duplicate_chunks(doc):
    with pytest.raises(ChunkingError, match="Duplicate"):
        chunk_documents([doc, doc], FakeTokenizer())


@pytest.mark.parametrize("size,overlap", [(0,0),(10,10),(10,-1),(10,11),(True,0),(10,1.5)])
def test_invalid_limits(doc, size, overlap):
    with pytest.raises(ChunkingError):
        chunk_document(doc, FakeTokenizer(), chunk_size=size, overlap=overlap)


def test_slow_tokenizer(doc):
    tokenizer = FakeTokenizer()
    tokenizer.is_fast = False
    with pytest.raises(ChunkingError, match="fast tokenizer"):
        chunk_document(doc, tokenizer)


def test_empty_tokenization(doc):
    with pytest.raises(ChunkingError):
        chunk_document(replace(doc, text=" "), FakeTokenizer())


def test_bad_offsets(doc):
    class BrokenTokenizer(FakeTokenizer):
        def __call__(self, text, **kwargs):
            return {"input_ids": [0], "offset_mapping": [(0, len(text)+1)]}
    with pytest.raises(ChunkingError, match="Invalid token offsets"):
        chunk_document(doc, BrokenTokenizer())


def test_multiple_documents(doc):
    chunks = chunk_documents([doc, replace(doc, document_id="other")], FakeTokenizer())
    assert len(chunks) == 2
    assert len({c.chunk_id for c in chunks}) == 2


def test_subword_boundary_avoids_split_when_possible():
    class CharacterTokenizer(FakeTokenizer):
        def __call__(self, text, **kwargs):
            offsets = [(i, i+1) for i, c in enumerate(text) if not c.isspace()]
            return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}
    doc = Document("subword", "Title", "test", "abc def ghi", "https://example.com")
    chunks = chunk_document(doc, CharacterTokenizer(), chunk_size=5, overlap=0)
    assert [c.text for c in chunks] == ["abc", "def", "ghi"]


def test_retokenization_size_checked(doc):
    class ExpandingTokenizer(FakeTokenizer):
        def __call__(self, text, **kwargs):
            result = super().__call__(text, **kwargs)
            if not kwargs.get("return_offsets_mapping"):
                result["input_ids"].append(99)
            return result
    chunks = chunk_document(doc, ExpandingTokenizer(), chunk_size=10, overlap=3)
    assert chunks[0].token_end == 9
    assert chunks[0].token_count == 10
    assert chunks[-1].token_end == 30
    assert all(c.token_count <= 10 for c in chunks)
