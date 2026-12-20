"""Explicit HTTP contracts; never return the internal AgentResponse directly."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.agent.schemas import ExecutionBudget, MAX_AGENT_QUERY_LENGTH, PromptVariant, TerminalStatus, TokenUsage


class PublicModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class AskRequest(PublicModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                            max_length=MAX_AGENT_QUERY_LENGTH)]
    prompt_variant: PromptVariant = "customised"


class HealthResponse(PublicModel):
    status: Literal["ok"] = "ok"
    service: Literal["TechMentor"] = "TechMentor"
    api_version: Literal["1.0.0"] = "1.0.0"


class Source(PublicModel):
    citation_id: str
    title: str
    source_type: Literal["curated_note", "web"]
    source_url: str | None
    source_url_role: Literal["further_reading", "retrieved_source"]


class Action(PublicModel):
    tool_name: Literal["calculator", "web_search", "retrieve_documents", "unsupported"]
    step: int
    status: Literal["success", "error", "rejected"]
    purpose: str
    arguments: dict[str, str | int]
    result: int | float | None = None
    result_count: int | None = None
    elapsed_seconds: float


class PublicError(PublicModel):
    code: str
    message: str


class AskResponse(PublicModel):
    run_id: str
    model_id: str
    prompt_variant: PromptVariant
    status: TerminalStatus
    answer: str
    sources: list[Source]
    actions: list[Action]
    budget: ExecutionBudget
    token_usage: TokenUsage
    error: PublicError | None = None
    elapsed_seconds: float


class EvaluationScore(PublicModel):
    planned: Literal[30]
    passed: Annotated[int, Field(ge=0, le=30)]
    failed: Annotated[int, Field(ge=0, le=30)]
    pass_rate_percent: Annotated[float, Field(ge=0, le=100)]
    model_failure_count: Annotated[int, Field(ge=0, le=30)]


class EvaluationResponse(PublicModel):
    benchmark_id: Literal["techmentor-benchmark-v1"]
    mode: Literal["live_model_frozen_web"]
    baseline: EvaluationScore
    customised: EvaluationScore
    review_method: Literal["AI-assisted rubric review"] = "AI-assisted rubric review"
