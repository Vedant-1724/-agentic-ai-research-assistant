"""Configured runner adapter and allowlisted, redacted public projection."""
import re
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit
import json

from src.agent.schemas import AgentInput, AgentResponse
from src.observability.tracer import RunTrace, configured_secrets
from src.api.schemas import Action, AskResponse, EvaluationResponse, EvaluationScore, PublicError, Source

Executor = Callable[[AgentInput], tuple[AgentResponse, tuple[str, ...]]]
ROOT = Path(__file__).resolve().parents[2]
PURPOSES = {
    "calculator": "Perform the requested mathematical calculation.",
    "retrieve_documents": "Retrieve relevant local technical notes.",
    "web_search": "Search external sources for relevant information.",
    "unsupported": "Reject an unsupported tool request.",
}
ERROR_MESSAGES = {
    "MODEL_BINDING": "The model could not be initialised.",
    "MODEL_FAILURE": "The model request failed. Check provider availability and try again later.",
    "MODEL_USAGE": "The model returned invalid token accounting.",
    "MODEL_PROTOCOL": "The model returned an invalid tool request.",
    "MODEL_BUDGET": "The model step limit was reached.",
    "EXECUTION_BUDGET": "The execution budget was exhausted.",
    "EMPTY_ANSWER": "The model returned no usable answer.",
    "INVALID_CITATION": "The answer contained an unrecognised citation.",
    "MISSING_CITATION": "Retrieved evidence was not cited.",
    "TOOL_ISSUES": "One or more tool requests failed or were rejected.",
}


def configured_execute(request: AgentInput):
    """Import the provider and load settings only when an actual run is requested."""
    from src.config import get_settings
    from src.agent.runner import run_agent

    settings = get_settings()
    secrets = configured_secrets(settings)
    response = run_agent(request, settings=settings)
    return response, secrets


def _public_url(url: str, sanitizer: RunTrace) -> str | None:
    # Never expose a URL containing a detected secret. Keep only valid HTTP(S)
    # references; Citation validates credentials, whitespace and port already.
    if sanitizer.text(url, 2048) != url:
        return None
    parsed = urlsplit(url)
    return url if parsed.scheme in {"http", "https"} and parsed.hostname else None


def public_response(response: AgentResponse, secrets: tuple[str, ...],
                    elapsed_seconds: float) -> AskResponse:
    if not isinstance(response, AgentResponse) or not re.fullmatch(r"[0-9a-f]{32}", response.run_id):
        raise ValueError("Invalid agent result.")
    sanitizer = RunTrace(None, response.run_id, secrets=secrets)
    actions = []
    for record in response.tool_records:
        name = record.tool_name if record.tool_name in PURPOSES else "unsupported"
        args = sanitizer.arguments(name, record.arguments)
        result = record.output.get("result")
        count = record.output.get("result_count")
        actions.append(Action(
            tool_name=name, step=record.step, status=record.status, purpose=PURPOSES[name],
            arguments=args,
            result=result if name == "calculator" and record.status == "success"
                and type(result) in (int, float) else None,
            result_count=count if name in {"web_search", "retrieve_documents"}
                and record.status == "success" and type(count) is int else None,
            elapsed_seconds=round(record.elapsed_seconds, 6),
        ))
    sources = [
        Source(citation_id=sanitizer.text(c.citation_id, 300), title=sanitizer.text(c.title, 300),
               source_type=c.source_type, source_url=_public_url(c.source_url, sanitizer),
               source_url_role=c.source_url_role)
        for c in response.citations
    ]
    error = None
    if response.error is not None:
        code = response.error.code if response.error.code in ERROR_MESSAGES else "AGENT_ERROR"
        error = PublicError(code=code, message=ERROR_MESSAGES.get(code, "The agent did not complete successfully."))
    return AskResponse(
        run_id=response.run_id, model_id=sanitizer.text(response.model_id, 150),
        prompt_variant=response.prompt_variant, status=response.status,
        answer=sanitizer.text(response.answer, 32000), sources=sources, actions=actions,
        budget=response.budget, token_usage=response.token_usage, error=error,
        elapsed_seconds=round(elapsed_seconds, 6),
    )


def load_public_evaluation(directory: Path) -> EvaluationResponse:
    """Expose only validated aggregates from the final, public reports."""
    scores = {}
    fingerprints = []
    for variant in ("baseline", "customised"):
        report = json.loads((directory / f"{variant}_summary.json").read_text(encoding="utf-8"))
        metadata, metrics = report["metadata"], report["metrics"]
        if (metadata["benchmark_id"] != "techmentor-benchmark-v1"
                or metadata["mode"] != "live_model_frozen_web"
                or metadata["prompt"]["variant"] != variant or metrics["final"] is not True
                or metrics["planned"] != 30 or metrics["attempted"] != 30
                or metrics["not_run"] != 0 or metrics["pending_review"] != 0
                or metrics["passed"] + metrics["failed"] != 30
                or metrics["pass_rate_percent"] != round(metrics["passed"] / 30 * 100, 2)):
            raise ValueError("Evaluation results are missing or incomplete.")
        fingerprints.append({key: metadata[key] for key in (
            "benchmark_sha256", "corpus_sha256", "fixture_sha256", "model_id"
        )})
        scores[variant] = EvaluationScore(**{k: metrics[k] for k in (
            "planned", "passed", "failed", "pass_rate_percent", "model_failure_count"
        )})
    if fingerprints[0] != fingerprints[1]:
        raise ValueError("Evaluation variants differ.")
    return EvaluationResponse(benchmark_id="techmentor-benchmark-v1", mode="live_model_frozen_web", **scores)
