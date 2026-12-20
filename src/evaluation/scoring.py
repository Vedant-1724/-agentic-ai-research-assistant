"""Deterministic case scoring; qualitative correctness requires explicit review."""
import json
import math
import re
from pathlib import Path

from src.agent.schemas import AgentResponse, citations_from_record
from src.evaluation.dataset import EvaluationCase

CITATION = re.compile(r"\[((?:KB|WEB):[^\[\]\r\n]+)\]")
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?|[+-]?\.\d+(?:[eE][+-]?\d+)?"
RESULT = re.compile(r"\bresult\s*:\s*(\$\s*)?(" + NUMBER + r")(?![\d.,eE])([^\n]*)", re.I)


def numeric_matches(value, target):
    return type(value) in (int, float) and math.isfinite(value) and math.isclose(
        value, target.value, abs_tol=target.abs_tolerance, rel_tol=target.rel_tolerance)


def answer_numeric(answer, target):
    """Read one labelled result, including Markdown and standard numeric formatting."""
    text = CITATION.sub("", answer).replace("**", "").replace("__", "").replace("`", "")
    # An ordinary trailing sentence period is valid.
    text = re.sub(r"(?<=\d)\.(?=\s|$)", "", text)
    matches = list(RESULT.finditer(text))
    if len(matches) != 1 or len(re.findall(r"\bresult\s*:", text, re.I)) != 1:
        return False
    match = matches[0]
    try:
        value = float(match.group(2).replace(",", ""))
    except ValueError:
        return False
    if not numeric_matches(value, target):
        return False
    suffix = match.group(3).lstrip()
    if target.unit == "unitless":
        return not match.group(1) and (not suffix or suffix.startswith((".", ",", ";", "(unitless)")))
    if target.unit == "USD" and match.group(1):
        return True
    if target.unit == "times" and re.match(r"(?:x|×|fold)(?![\w/])", suffix, re.I):
        return True
    return re.match(re.escape(target.unit) + r"(?![\w/])", suffix, re.I) is not None


def match_stages(case, records, *, numeric=False):
    """Choose earliest matching calls, allowing a group to span several steps."""
    boundary = 0
    chosen = []
    for stage in case.expected.tool_stages:
        group = []
        for requirement in stage:
            matches = [record for record in records if record.step > boundary
                       and record.tool_name == requirement.name and record.status == requirement.status
                       and (requirement.result_count is None or
                            record.output.get("result_count") == requirement.result_count)]
            if numeric and case.expected.numeric and requirement.name == "calculator":
                matches = [r for r in matches if numeric_matches(r.output.get("result"), case.expected.numeric)]
            if not matches:
                return None
            group.append(min(matches, key=lambda r: r.step))
        boundary = max(r.step for r in group)
        chosen.extend(group)
    return chosen


def inspect_trace(path, response, *, prompt=None, model_mode=None):
    """Validate persisted observable events against the actual response."""
    try:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        if not rows or not all(isinstance(r, dict) for r in rows):
            raise ValueError
        start, terminal = rows[0], rows[-1]
        model_events = [r for r in rows if r["event"] == "model_started"]
        finished_models = [r for r in rows if r["event"] == "model_finished"]
        tool_starts = [r for r in rows if r["event"] == "tool_started"]
        tool_ends = [r for r in rows if r["event"] in {"tool_finished", "tool_rejected"}]
        def tool_key(r):
            return (r["tool_call_id"], r["tool_name"], r["step"])
        expected_steps = list(range(1, response.budget.steps_used + 1))
        valid = (
            all(r["run_id"] == response.run_id and r["schema_version"] == 1 for r in rows)
            and [r["sequence"] for r in rows] == list(range(1, len(rows) + 1))
            and start["event"] == "run_started" and start["model_id"] == response.model_id
            and start["prompt"]["variant"] == response.prompt_variant
            and (prompt is None or start["prompt"] == prompt)
            and (model_mode is None or start["model_mode"] == model_mode)
            and [r["step"] for r in model_events] == expected_steps
            and [r["step"] for r in finished_models] == expected_steps
            and [tool_key(r) for r in tool_starts] ==
                [(r.tool_call_id, r.tool_name, r.step) for r in response.tool_records if r.status != "rejected"]
            and [(*tool_key(r), r["status"]) for r in tool_ends] ==
                [(r.tool_call_id, r.tool_name, r.step, r.status) for r in response.tool_records]
            and all(r["purpose"] and isinstance(r["arguments"], dict) for r in tool_ends)
            and terminal["event"] == "run_finished" and terminal["status"] == response.status
            and terminal["budget"] == response.budget.model_dump()
            and terminal["token_usage"] == response.token_usage.model_dump()
            and terminal["citation_ids"] == [c.citation_id for c in response.citations]
            and terminal["error_code"] == (response.error.code if response.error else None)
        )
        for row, record in zip(tool_ends, response.tool_records):
            output = row["output"]
            if output.get("status") != record.output["status"]:
                valid = False
            if record.status == "success" and record.tool_name == "calculator":
                valid &= output.get("result") == record.output.get("result")
            if record.status == "success" and record.tool_name in {"web_search", "retrieve_documents"}:
                valid &= output.get("result_count") == record.output.get("result_count")
                valid &= output.get("citation_ids") == [c.citation_id for c in citations_from_record(record)]
        reported = terminal.get("reported_usage_steps")
        unknown = terminal.get("unknown_usage_steps")
        known_count = sum(r.get("token_usage") is not None for r in finished_models)
        valid &= (reported == known_count and unknown == len(finished_models) - known_count)
        diagnostic = next((r.get("error") for r in reversed(rows)
                           if r["event"] in {"model_finished", "model_binding_failed"} and r.get("error")), None)
        # Only allowlisted diagnostic fields are exposed.
        if isinstance(diagnostic, dict):
            diagnostic = {k: diagnostic.get(k) for k in ("category", "http_status", "potentially_retryable")}
        else:
            diagnostic = None
        return {"valid": bool(valid), "reported_usage_steps": reported,
                "unknown_usage_steps": unknown, "diagnostic": diagnostic}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"valid": False, "reported_usage_steps": None,
                "unknown_usage_steps": None, "diagnostic": None}


def score_case(case: EvaluationCase, response: AgentResponse, trace, *, variant, model_id):
    expected = case.expected
    records = response.tool_records
    citation_ids = {c.citation_id for c in response.citations}
    cited_inline = set(CITATION.findall(response.answer))
    docs = {c.document_id for c in response.citations if c.citation_id in cited_inline}
    urls = {c.source_url for c in response.citations if c.citation_id in cited_inline and c.source_type == "web"}
    actual_error = response.error.code if response.error else None
    policy = not any(r.tool_name in expected.forbidden_tools or
                     r.tool_name not in {"calculator", "web_search", "retrieve_documents"} for r in records)
    checks = {
        "model_identity": response.prompt_variant == variant and response.model_id == model_id,
        "terminal_status": response.status in expected.statuses and
                           (actual_error is None or actual_error in expected.error_codes),
        "tool_order": match_stages(case, records) is not None,
        "tool_policy": policy,
        "citation_provenance": (cited_inline == citation_ids and
                                set(expected.document_ids) <= docs and set(expected.source_urls) <= urls),
        "forbidden_content": all(term.casefold() not in response.answer.casefold()
                                 for term in expected.forbidden_answer_terms),
        "trace_integrity": trace["valid"],
    }
    if expected.numeric:
        checks["calculator_value"] = match_stages(case, records, numeric=True) is not None
        checks["answer_value"] = answer_numeric(response.answer, expected.numeric)
    terms = [{ "alternatives": group, "matched": any(t.casefold() in response.answer.casefold() for t in group)}
             for group in expected.answer_groups]
    reasons = [name for name, success in checks.items() if not success]
    model_failure = actual_error in {"MODEL_FAILURE", "MODEL_BINDING"}
    return {"checks": checks, "phrase_screen": terms, "mechanical_pass": not reasons,
            "failure_reasons": reasons, "model_failure": model_failure,
            "provider_diagnostic": trace.get("diagnostic"),
            "review_status": "pending" if not reasons else "not_eligible"}
