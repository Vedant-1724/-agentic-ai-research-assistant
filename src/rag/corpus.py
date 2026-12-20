"""Load and validate the versioned, project-authored technical corpus."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

from src.rag.constants import CORPUS_VERSION


class CorpusError(ValueError):
    """Raised when corpus input is invalid."""


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    topic: str
    text: str
    source_url: str  # Further-reading reference, not a scraped page.
    source_type: str = "curated_note"

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def clean_text(text: str) -> str:
    """Normalise line endings and whitespace without removing code/punctuation."""
    if not isinstance(text, str):
        raise CorpusError("Document text must be a string.")
    text = unicodedata.normalize("NFC", text.lstrip("\ufeff"))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n")


def _required_string(row: dict, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CorpusError(f"Missing or invalid document field: {key}")
    return value.strip()


def _valid_source(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        return (parsed.scheme == "https" and bool(parsed.hostname)
                and parsed.username is None and parsed.password is None
                and not any(c.isspace() for c in url))
    except ValueError:
        return False


def load_documents(path: Path | str) -> list[Document]:
    """Read a UTF-8 JSON corpus, rejecting malformed or duplicate records."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CorpusError(f"Cannot read corpus: {path.name} ({type(exc).__name__})") from exc
    if not isinstance(payload, dict) or payload.get("corpus_version") != CORPUS_VERSION:
        raise CorpusError("Unsupported corpus version.")
    rows = payload.get("documents")
    if not isinstance(rows, list) or not rows:
        raise CorpusError("Corpus must contain at least one document.")
    documents = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise CorpusError("Each document must be an object.")
        doc_id = _required_string(row, "document_id")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", doc_id):
            raise CorpusError(f"Invalid document ID: {doc_id}")
        if doc_id in seen:
            raise CorpusError(f"Duplicate document ID: {doc_id}")
        text = clean_text(row.get("text"))
        if not text:
            raise CorpusError(f"Empty document: {doc_id}")
        source = _required_string(row, "source_url")
        if not _valid_source(source):
            raise CorpusError(f"Invalid reference URL: {doc_id}")
        if row.get("source_type") != "curated_note":
            raise CorpusError(f"Unsupported source type: {doc_id}")
        documents.append(Document(doc_id, _required_string(row, "title"),
                                  _required_string(row, "topic"), text, source))
        seen.add(doc_id)
    return sorted(documents, key=lambda d: d.document_id)
