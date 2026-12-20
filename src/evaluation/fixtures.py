"""Deterministic, synthetic frozen web evidence for matched evaluations."""
import json
import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data/fixtures/web_fixtures_v1.json"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class FixtureRecord(Schema):
    title: Annotated[str, StringConstraints(min_length=1, max_length=300)]
    url: Annotated[str, StringConstraints(pattern=r"^https://[a-z0-9-]+\.example/[a-z0-9/-]+$")]
    content: Annotated[str, StringConstraints(min_length=1, max_length=1500)]
    score: Annotated[float, Field(ge=0, le=1)]


class FixtureGroup(Schema):
    key: Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9]+$")]
    results: Annotated[list[FixtureRecord], Field(max_length=5)]


class FixtureCatalog(Schema):
    schema_version: Literal[1]
    mode: Literal["synthetic_frozen"]
    groups: Annotated[list[FixtureGroup], Field(min_length=1)]

    @model_validator(mode="after")
    def unique(self):
        keys = [g.key.casefold() for g in self.groups]
        urls = [r.url for g in self.groups for r in g.results]
        if len(set(keys)) != len(keys) or len(set(urls)) != len(urls):
            raise ValueError("Duplicate fixture key or URL.")
        return self


def load_fixtures(path=DEFAULT_PATH):
    return FixtureCatalog.model_validate(json.loads(Path(path).read_text(encoding="utf-8-sig")))


def search_fixture(query, max_results=5, *, catalog):
    """Search only by query text and shared catalog, never by case or answer key."""
    if not isinstance(query, str) or not query.strip() or len(query) > 400:
        return {"status": "error", "error": "Invalid fixture search query."}
    if type(max_results) is not int or not 1 <= max_results <= 20:
        return {"status": "error", "error": "Invalid fixture search result limit."}
    tokens = set(re.findall(r"[A-Za-z0-9]+", query.casefold()))
    matched = [r for group in catalog.groups if group.key.casefold() in tokens for r in group.results]
    matched.sort(key=lambda r: (-r.score, r.url))
    results = [r.model_dump() for r in matched[:max_results]]
    return {"status": "success", "query": query, "result_count": len(results), "results": results}
