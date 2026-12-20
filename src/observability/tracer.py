"""Per-run local JSONL traces. Only selected observable fields are persisted."""
import json
import logging
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from src.agent.schemas import citations_from_record

logger = logging.getLogger(__name__)
SECRET_NAMES = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "TAVILY_API_KEY",
                "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
REDACTED = "[REDACTED]"
TOOL_FIELDS = {
    "calculator": ("expression",),
    "web_search": ("query", "max_results"),
    "retrieve_documents": ("query", "top_k"),
}
SECRET_PATTERN = re.compile(
    r"AIza[\w-]{20,}|tvly-[\w-]{10,}|(?:sk-|lsv2_)[\w-]{12,}"
    r"|(?i:bearer\s+[^\s,;]+)"
    r"|(?i:(?:api[_ -]?key|password|secret|token)\s*[:=]\s*[\"']?[^\s,;\"']+)"
)
HTTP_CODES = {400, 401, 403, 404, 408, 409, 422, 429, 500, 502, 503, 504}
RETRYABLE = {408, 429, 500, 502, 503, 504}


def configured_secrets(settings):
    values = [os.environ.get(name) for name in SECRET_NAMES]
    for name in SECRET_NAMES:
        value = getattr(settings, name.lower(), None)
        if callable(getattr(value, "get_secret_value", None)):
            value = value.get_secret_value()
        values.append(value)
    return tuple(sorted({v for v in values if isinstance(v, str) and v},
                        key=len, reverse=True))


def classify_error(exc):
    """Return only safe diagnostic categories from a bounded exception chain."""
    seen = set()
    current = exc
    timeout = False
    for _ in range(12):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        timeout |= isinstance(current, TimeoutError)
        for attr in ("status_code", "code"):
            try:
                value = getattr(current, attr, None)
            except Exception:
                continue
            if type(value) is int and value in HTTP_CODES:
                category = ("timeout" if value in {408, 504} else
                            "rate_limit" if value == 429 else
                            "provider_error" if value >= 500 else "request_error")
                return {"category": category, "http_status": value,
                        "potentially_retryable": value in RETRYABLE}
        current = current.__cause__ or current.__context__
    return {"category": "timeout" if timeout else "unknown",
            "http_status": None, "potentially_retryable": True if timeout else None}


class RunTrace:
    """One writer per run. A write failure disables it and warns without exposing paths."""

    def __init__(self, directory, run_id, *, secrets=(), include_inputs=True):
        if not re.fullmatch(r"[0-9a-f]{32}", run_id):
            raise ValueError("Invalid trace run ID.")
        self.run_id = run_id
        self.path = Path(directory) / f"{run_id}.jsonl" if directory is not None else None
        self.enabled = self.path is not None
        self.secrets = tuple(sorted((v for v in secrets if v), key=len, reverse=True))
        self.include_inputs = include_inputs
        self.sequence = 0
        self.started = perf_counter()
        self.reported_usage_steps = 0
        self.unknown_usage_steps = 0
        if self.enabled:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive creation prevents an accidental overwrite.
                with self.path.open("x", encoding="utf-8"):
                    pass
            except OSError:
                self._disable()

    def _disable(self):
        self.enabled = False
        logger.warning("Agent trace could not be written. Trace may be incomplete.")

    def text(self, value, limit=1000):
        if not isinstance(value, str):
            return None
        for secret in self.secrets:
            value = value.replace(secret, REDACTED)
        value = SECRET_PATTERN.sub(REDACTED, value)
        return value if len(value) <= limit else value[:limit] + "[TRUNCATED]"

    def _safe(self, value):
        # Event structure is constructed internally. Redact text in all fields.
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {k: self._safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._safe(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def emit(self, event, **fields):
        if not self.enabled:
            return
        row = {"schema_version": 1, "run_id": self.run_id,
               "sequence": self.sequence + 1,
               "timestamp": datetime.now(timezone.utc).isoformat(),
               "elapsed_seconds": round(perf_counter() - self.started, 6),
               "event": event, **self._safe(fields)}
        try:
            line = json.dumps(row, ensure_ascii=True, allow_nan=False)
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(line + "\n")
            self.sequence += 1
        except (OSError, ValueError, TypeError):
            self._disable()

    def arguments(self, name, arguments):
        selected = {}
        for key in TOOL_FIELDS.get(name, ()):
            if key not in arguments:
                continue
            value = arguments[key]
            if isinstance(value, str):
                selected[key] = self.text(value, 1000) if self.include_inputs else "[OMITTED]"
            elif type(value) is int and key in {"top_k", "max_results"}:
                selected[key] = value
            else:
                selected[key] = "[INVALID OR OMITTED]"
        return selected

    def tool_started(self, call, step, purpose):
        if not self.enabled:
            return
        self.emit("tool_started", tool_call_id=call["id"], tool_name=call["name"],
                  step=step, purpose=purpose,
                  arguments=self.arguments(call["name"], call["args"]))

    def tool_finished(self, record):
        if not self.enabled:
            return
        output = {"status": record.output["status"]}
        if record.status == "success":
            if record.tool_name == "calculator":
                output["result"] = record.output.get("result")
            elif record.tool_name in {"retrieve_documents", "web_search"}:
                output["result_count"] = record.output["result_count"]
                output["citation_ids"] = [
                    c.citation_id for c in citations_from_record(record)
                ]
        elif record.status == "rejected":
            # This reason comes from the fixed local preflight messages.
            output["reason"] = record.output["error"]
        else:
            # Tool error messages can come from external services.
            output["reason"] = "Tool execution failed."
        self.emit("tool_rejected" if record.status == "rejected" else "tool_finished",
                  tool_call_id=record.tool_call_id, tool_name=record.tool_name,
                  step=record.step, purpose=record.purpose,
                  arguments=self.arguments(record.tool_name, record.arguments),
                  status=record.status, output=output,
                  duration_seconds=round(record.elapsed_seconds, 6))

    def model_finished(self, step, start, *, status, usage=None, error=None):
        if usage is None:
            self.unknown_usage_steps += 1
        else:
            self.reported_usage_steps += 1
        self.emit("model_finished", step=step, status=status, token_usage=usage,
                  duration_seconds=round(perf_counter() - start, 6), error=error)

    def finish(self, response):
        self.emit("run_finished", status=response.status,
                  budget=response.budget.model_dump(),
                  token_usage=response.token_usage.model_dump(),
                  reported_usage_steps=self.reported_usage_steps,
                  unknown_usage_steps=self.unknown_usage_steps,
                  tool_record_count=len(response.tool_records),
                  citation_ids=[c.citation_id for c in response.citations],
                  error_code=response.error.code if response.error else None)
