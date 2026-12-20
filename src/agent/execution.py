"""Provider-independent dispatch, accounting, and final citation selection."""
import json
import re
from time import perf_counter
from typing import Any

from src.agent.schemas import (
    AgentError, BudgetExceeded, ExecutionBudget, ToolCallRecord,
    citations_from_record,
)

PURPOSES = {
    "calculator": "Perform the requested mathematical calculation.",
    "web_search": "Search external sources for relevant information.",
    "retrieve_documents": "Retrieve relevant local technical notes.",
}
MAX_BATCH_CALLS = 100
CITATION_PATTERN = re.compile(r"\[((?:KB|WEB):[^\[\]\r\n]*)\]")


class ProtocolError(ValueError):
    """Malformed model tool-call protocol; no batch dispatch is safe."""


def _signature(name: str, arguments: dict) -> str:
    return json.dumps([name, arguments], sort_keys=True, allow_nan=False,
                      separators=(",", ":"))


def _argument_error(name: str, arguments: dict) -> str | None:
    if name not in PURPOSES:
        return "Unknown tool name."
    required, optional, length = {
        "calculator": ("expression", None, 500),
        "web_search": ("query", "max_results", 400),
        "retrieve_documents": ("query", "top_k", 1000),
    }[name]
    allowed = {required} | ({optional} if optional else set())
    if not set(arguments) <= allowed or required not in arguments:
        return "Unexpected or missing tool arguments."
    value = arguments[required]
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > length:
        return "Invalid tool text argument."
    if optional in arguments and (type(arguments[optional]) is not int
                                  or not 1 <= arguments[optional] <= 20):
        return "Invalid tool result limit."
    return None


def _record(call: dict, step: int, status: str, output: dict, elapsed: float = 0.0):
    return ToolCallRecord(
        tool_call_id=call["id"], tool_name=call["name"], step=step,
        arguments=call["args"], status=status, output=output,
        purpose=PURPOSES.get(call["name"], "Reject an unsupported tool request."),
        elapsed_seconds=elapsed,
    )


def _error_output(message: str) -> dict:
    return {"status": "error", "error": message}


def plan_batch(calls: list[dict], records: list[ToolCallRecord], tools: dict[str, Any]):
    """Validate all IDs and arguments before any tool is invoked."""
    if not isinstance(calls, list) or not 1 <= len(calls) <= MAX_BATCH_CALLS:
        raise ProtocolError("Invalid tool-call batch size.")
    ids = {record.tool_call_id for record in records}
    seen = {_signature(record.tool_name, record.arguments) for record in records}
    plan = []
    for call in calls:
        if not isinstance(call, dict):
            raise ProtocolError("Malformed tool call.")
        call_id, name, args = (call.get(key) for key in ("id", "name", "args"))
        if (not isinstance(call_id, str) or not call_id or call_id.strip() != call_id
                or not isinstance(name, str) or not name or name.strip() != name
                or not isinstance(args, dict)):
            raise ProtocolError("Malformed tool-call ID, name or arguments.")
        if call_id in ids:
            raise ProtocolError("Duplicate tool-call ID.")
        ids.add(call_id)
        # The record schema requires strict JSON data; validate even rejected calls.
        try:
            _record(call, 1, "rejected", _error_output("Preflight validation."))
            signature = _signature(name, args)
        except (TypeError, ValueError) as exc:
            raise ProtocolError("Tool arguments are not valid JSON data.") from exc
        reason = _argument_error(name, args)
        if reason is None and name not in tools:
            reason = "Tool is unavailable."
        if reason is None and signature in seen:
            reason = "Identical tool call already requested; use existing evidence."
        seen.add(signature)
        plan.append((call, reason))
    return plan


def dispatch_batch(calls: list[dict], records: list[ToolCallRecord],
                   budget: ExecutionBudget, tools: dict[str, Any], *, trace=None):
    """Dispatch sequentially; reserve the entire eligible batch before execution."""
    if not budget.steps_used:
        raise ProtocolError("No model step has been recorded.")
    if not budget.remaining_steps:
        raise BudgetExceeded("No remaining model step to process tool results.")
    plan = plan_batch(calls, records, tools)
    eligible = sum(reason is None for _, reason in plan)
    reserved = budget.consume_tool_calls(eligible) if eligible else budget
    new_records = []
    for call, reason in plan:
        if reason is not None:
            record = _record(call, budget.steps_used, "rejected", _error_output(reason))
            new_records.append(record)
            if trace is not None:
                trace.tool_finished(record)
            continue
        if trace is not None:
            trace.tool_started(call, budget.steps_used, PURPOSES[call["name"]])
        start = perf_counter()
        try:
            output = tools[call["name"]].invoke(dict(call["args"]))
            if not isinstance(output, dict) or output.get("status") not in {"success", "error"}:
                raise ValueError("Invalid tool output.")
            record = _record(call, budget.steps_used, output["status"], output,
                             perf_counter() - start)
            if record.status == "success" and record.tool_name == "calculator":
                if type(record.output.get("result")) not in (int, float):
                    raise ValueError("Invalid calculation result.")
            citations_from_record(record)  # Fail closed on malformed evidence.
        except Exception:
            # Do not expose raw provider exceptions, stack traces, or secret values.
            record = _record(call, budget.steps_used, "error",
                             _error_output("Tool execution failed or returned invalid data."),
                             perf_counter() - start)
        new_records.append(record)
        if trace is not None:
            trace.tool_finished(record)
    return reserved, new_records


def tool_payload(record: ToolCallRecord) -> str:
    """Add citation handles for the model, without modifying actual recorded output."""
    return json.dumps({"output": record.output,
                       "evidence": [c.model_dump(mode="json") for c in citations_from_record(record)]},
                      ensure_ascii=False, allow_nan=False)


def finalize_answer(text: str, records: list[ToolCallRecord]) -> dict:
    """Select known bracketed citations only; flag incomplete or invalid answers."""
    available = {c.citation_id for record in records for c in citations_from_record(record)}
    selected = []
    invalid = False

    def replace(match):
        nonlocal invalid
        cid = match.group(1)
        if cid not in available:
            invalid = True
            return ""
        if cid not in selected:
            selected.append(cid)
        return match.group(0)

    answer = CITATION_PATTERN.sub(replace, text).strip()
    if not answer or not CITATION_PATTERN.sub("", answer).strip():
        return {"status": "failed", "answer": "", "selected_citation_ids": [],
                "error": AgentError(code="EMPTY_ANSWER", message="Model returned no usable answer.")}
    issue = None
    if invalid:
        issue = AgentError(code="INVALID_CITATION", message="Unrecognised citation markers were removed.")
    elif available and not selected:
        issue = AgentError(code="MISSING_CITATION", message="Retrieved evidence was not cited in the answer.")
    elif any(record.status != "success" for record in records):
        issue = AgentError(code="TOOL_ISSUES", message="One or more tool requests failed or were rejected.")
    return {"status": "partial" if issue else "completed", "answer": answer,
            "selected_citation_ids": selected, "error": issue}
