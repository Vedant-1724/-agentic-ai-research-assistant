"""Validated, provider-independent contracts for TechMentor agent runs."""
from hashlib import sha256
import json
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

MAX_AGENT_QUERY_LENGTH = 8000
PromptVariant = Literal["baseline", "customised"]
AgentStatus = Literal["running", "completed", "partial", "failed", "budget_exhausted"]
TerminalStatus = Literal["completed", "partial", "failed", "budget_exhausted"]
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Count = Annotated[int, Field(ge=0)]


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True,
                              allow_inf_nan=False, hide_input_in_errors=True)


class AgentInput(Contract):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                            max_length=MAX_AGENT_QUERY_LENGTH)]
    prompt_variant: PromptVariant = "baseline"


class BudgetExceeded(RuntimeError):
    """An attempted logical execution would exceed its configured limit."""


class ExecutionBudget(Contract):
    max_steps: Annotated[int, Field(ge=1, le=50)] = 10
    max_tool_calls: Annotated[int, Field(ge=1, le=100)] = 15
    steps_used: Count = 0
    tool_calls_used: Count = 0

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        if self.steps_used > self.max_steps or self.tool_calls_used > self.max_tool_calls:
            raise ValueError("Execution budget exceeded.")
        return self

    @property
    def remaining_steps(self) -> int:
        return self.max_steps - self.steps_used

    @property
    def remaining_tool_calls(self) -> int:
        return self.max_tool_calls - self.tool_calls_used

    def consume_step(self) -> Self:
        """Reserve one logical model invocation, including failed attempts."""
        if not self.remaining_steps:
            raise BudgetExceeded("Model step limit reached.")
        return type(self).model_validate({**self.model_dump(), "steps_used": self.steps_used + 1})

    def consume_tool_calls(self, count: int = 1) -> Self:
        """Reserve calls before dispatch; each attempted tool execution counts."""
        if type(count) is not int or count < 1:
            raise ValueError("Tool reservation must be a positive integer.")
        if count > self.remaining_tool_calls:
            raise BudgetExceeded("Tool call limit reached.")
        return type(self).model_validate({**self.model_dump(),
                                         "tool_calls_used": self.tool_calls_used + count})


class TokenUsage(Contract):
    input_tokens: Count = 0
    output_tokens: Count = 0
    total_tokens: Count = 0

    def accumulate(self, other: "TokenUsage") -> "TokenUsage":
        # Provider-reported total is preserved independently, not recomputed.
        return TokenUsage(input_tokens=self.input_tokens + other.input_tokens,
                          output_tokens=self.output_tokens + other.output_tokens,
                          total_tokens=self.total_tokens + other.total_tokens)


class AgentError(Contract):
    code: NonEmpty
    message: NonEmpty
    retryable: bool = False


class ToolCallRecord(Contract):
    tool_call_id: NonEmpty
    tool_name: NonEmpty  # Unknown tool names can be recorded as rejected.
    step: Annotated[int, Field(ge=1)]
    arguments: dict[str, JsonValue]
    status: Literal["success", "error", "rejected"]
    output: dict[str, JsonValue]
    purpose: NonEmpty  # Observable action description, not model reasoning.
    elapsed_seconds: Annotated[float, Field(ge=0)] = 0.0

    @model_validator(mode="after")
    def validate_output(self) -> Self:
        expected = "success" if self.status == "success" else "error"
        if self.output.get("status") != expected:
            raise ValueError("Tool record and output status disagree.")
        if expected == "error":
            message = self.output.get("error")
            if not isinstance(message, str) or not message.strip():
                raise ValueError("Failed tool output requires an error message.")
        # JsonValue is recursive; this additionally excludes nonfinite numbers.
        json.dumps(self.arguments, allow_nan=False)
        json.dumps(self.output, allow_nan=False)
        return self


def _validate_url(url: str) -> None:
    if any(c.isspace() or ord(c) < 32 for c in url):
        raise ValueError("Invalid evidence URL.")
    try:
        parsed = urlsplit(url)
        valid = (parsed.scheme in {"http", "https"} and bool(parsed.hostname)
                 and parsed.username is None and parsed.password is None)
        _ = parsed.port  # Also reject malformed ports.
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("Invalid evidence URL.")


def web_citation_id(url: str) -> str:
    _validate_url(url)
    return "WEB:" + sha256(url.encode("utf-8")).hexdigest()


class Citation(Contract):
    citation_id: NonEmpty
    title: NonEmpty
    source_type: Literal["curated_note", "web"]
    source_url: NonEmpty
    source_url_role: Literal["further_reading", "retrieved_source"]
    content: NonEmpty
    document_id: NonEmpty | None = None
    chunk_id: NonEmpty | None = None

    @model_validator(mode="after")
    def validate_provenance(self) -> Self:
        _validate_url(self.source_url)
        if self.source_type == "curated_note":
            if (not self.document_id or not self.chunk_id
                    or self.source_url_role != "further_reading"
                    or self.citation_id != f"KB:{self.chunk_id}"):
                raise ValueError("Invalid local citation provenance.")
        elif (self.document_id is not None or self.chunk_id is not None
              or self.source_url_role != "retrieved_source"
              or self.citation_id != web_citation_id(self.source_url)):
            raise ValueError("Invalid web citation provenance.")
        return self


def citations_from_record(record: ToolCallRecord) -> list[Citation]:
    """Extract actual source candidates from successful retrieval/search outputs."""
    if record.status != "success" or record.tool_name not in {"web_search", "retrieve_documents"}:
        return []
    results = record.output.get("results")
    count = record.output.get("result_count")
    if not isinstance(results, list) or type(count) is not int or count != len(results):
        raise ValueError("Invalid evidence result count.")
    citations = []
    for item in results:
        if not isinstance(item, dict):
            raise ValueError("Invalid evidence result.")
        if record.tool_name == "retrieve_documents":
            citation = Citation.model_validate({key: item.get(key) for key in (
                "citation_id", "title", "source_type", "source_url", "source_url_role",
                "content", "document_id", "chunk_id")})
            if citation.source_type != "curated_note":
                raise ValueError("Expected local evidence.")
        else:
            url = item.get("url")
            if not isinstance(url, str):
                raise ValueError("Invalid web source URL.")
            citation = Citation(citation_id=web_citation_id(url), title=item.get("title"),
                                source_type="web", source_url=url,
                                source_url_role="retrieved_source", content=item.get("content"))
        citations.append(citation)
    if len({c.citation_id for c in citations}) != len(citations):
        raise ValueError("Duplicate citation IDs in tool output.")
    return citations


class AgentResponse(Contract):
    """Internal result for evaluation; not an automatically public/log-safe payload."""
    run_id: NonEmpty
    model_id: NonEmpty
    prompt_variant: PromptVariant
    status: TerminalStatus
    answer: str = ""
    budget: ExecutionBudget
    token_usage: TokenUsage
    tool_records: list[ToolCallRecord] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    error: AgentError | None = None

    @model_validator(mode="after")
    def validate_result(self) -> Self:
        if self.status in {"completed", "partial"} and not self.answer.strip():
            raise ValueError("A usable result requires a nonempty answer.")
        if (self.status == "completed") != (self.error is None):
            raise ValueError("Terminal error must match run status.")
        if len({r.tool_call_id for r in self.tool_records}) != len(self.tool_records):
            raise ValueError("Duplicate tool call IDs.")
        if sum(r.status != "rejected" for r in self.tool_records) != self.budget.tool_calls_used:
            raise ValueError("Tool records disagree with execution counters.")
        if any(r.step > self.budget.steps_used for r in self.tool_records):
            raise ValueError("Tool record refers to an unexecuted model step.")
        if len({c.citation_id for c in self.citations}) != len(self.citations):
            raise ValueError("Duplicate final citations.")
        available = {}
        for record in self.tool_records:
            for citation in citations_from_record(record):
                # Same web URL can be retrieved repeatedly with different excerpts.
                available.setdefault(citation.citation_id, []).append(citation)
        if any(c not in available.get(c.citation_id, []) for c in self.citations):
            raise ValueError("Final citation not present in actual tool evidence.")
        return self
