"""Small, loopback-only HTTP client using the existing public API contracts."""
from __future__ import annotations

import json
from http.client import HTTPException
import re
import socket
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.api.schemas import AskRequest, AskResponse, EvaluationResponse, HealthResponse

T = TypeVar("T", bound=BaseModel)
MAX_RESPONSE_BYTES = 1024 * 1024
DEFAULT_API_URL = "http://127.0.0.1:8000"


class ApiError(RuntimeError):
    """Display-safe message; never includes a raw provider or transport error."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ApiClient:
    def __init__(self, base_url: str = DEFAULT_API_URL):
        try:
            parsed = urlsplit(base_url)
            if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
                    or parsed.username is not None or parsed.password is not None
                    or parsed.port is None or parsed.path not in ("", "/")
                    or parsed.query or parsed.fragment):
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError("API endpoint must be an explicit HTTP loopback address.") from None
        self.base_url = f"http://127.0.0.1:{parsed.port}"
        self._opener = build_opener(ProxyHandler({}), NoRedirect())

    def _request(self, path: str, cls: type[T], timeout: float, body: dict | None = None) -> T:
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = Request(self.base_url + path, data=data, headers=headers,
                          method="POST" if body is not None else "GET")
        try:
            with self._opener.open(request, timeout=timeout) as response:
                if response.status != 200 or response.headers.get_content_type() != "application/json":
                    raise ApiError("The backend returned an unexpected response.")
                payload = response.read(MAX_RESPONSE_BYTES + 1)
                if len(payload) > MAX_RESPONSE_BYTES:
                    raise ApiError("The backend response exceeds the display limit.")
        except HTTPError as exc:
            code = exc.code
            exc.close()
            if code == 422:
                message = "The backend rejected the request. Check your question and prompt strategy."
            elif code == 503 and path == "/api/v1/ask":
                message = "The agent is busy. Wait for the active run to finish before submitting again."
            elif code == 503:
                message = "Final evaluation reports are unavailable."
            elif code in (502, 504):
                message = "The request did not complete. The backend may still be working."
            elif 300 <= code < 400:
                message = "An unexpected backend redirect was blocked."
            else:
                message = "The backend could not complete this request. Check its local terminal."
            raise ApiError(message) from None
        except (TimeoutError, socket.timeout):
            raise ApiError("The request timed out. The backend may still be working; do not immediately resubmit.") from None
        except URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise ApiError("The request timed out. The backend may still be working; do not immediately resubmit.") from None
            raise ApiError("Cannot reach the local backend. Start FastAPI on port 8000 and check again.") from None
        except (OSError, ValueError, HTTPException):
            raise ApiError("The local backend connection failed. Check its terminal.") from None
        try:
            if cls is HealthResponse and set(json.loads(payload)) != {"status", "service", "api_version"}:
                raise ValueError("Missing health fields.")
            return cls.model_validate_json(payload)
        except (ValidationError, ValueError, TypeError):
            raise ApiError("The backend returned data that does not match the API contract.") from None

    def health(self) -> HealthResponse:
        return self._request("/health", HealthResponse, timeout=3)

    def evaluation(self) -> EvaluationResponse:
        report = self._request("/api/v1/evaluation", EvaluationResponse, timeout=5)
        for score in (report.baseline, report.customised):
            if (score.passed + score.failed != score.planned
                    or score.model_failure_count > score.failed
                    or abs(score.pass_rate_percent - score.passed * 100 / score.planned) > 0.011):
                raise ApiError("The evaluation report contains inconsistent totals.")
        return report

    def ask(self, query: str, prompt_variant: str = "customised") -> AskResponse:
        try:
            request = AskRequest(query=query, prompt_variant=prompt_variant)
        except ValidationError:
            raise ApiError("Enter a nonempty question of at most 8000 characters and choose a supported strategy.") from None
        result = self._request("/api/v1/ask", AskResponse, timeout=600, body=request.model_dump())
        if (result.prompt_variant != request.prompt_variant
                or not re.fullmatch(r"[0-9a-f]{32}", result.run_id)
                or (result.status == "completed") != (result.error is None)
                or result.elapsed_seconds < 0
                or any(a.step < 1 or a.elapsed_seconds < 0 for a in result.actions)):
            raise ApiError("The backend returned inconsistent agent run metadata.")
        return result


def display_markdown(value: str) -> str:
    """Preserve LaTeX commands while escaping authored HTML and bracket links/images."""
    escaped = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # Do not double every backslash: a KaTeX command such as \frac or \text
    # must reach the markdown renderer intact. Normalise each bracket's
    # preceding backslash run to one escape, so even pre-escaped link syntax
    # remains inert. The caller also disables raw HTML.
    return re.sub(r"\\*([\[\]])", lambda match: "\\" + match.group(1), escaped)


def safe_source_url(value: str | None) -> str | None:
    """Permit only explicit, credential-free HTTP(S) links from projected citations."""
    if not value or len(value) > 2048 or any(c.isspace() or ord(c) < 32 for c in value):
        return None
    try:
        parsed = urlsplit(value)
        if (parsed.scheme in ("http", "https") and parsed.hostname
                and parsed.username is None and parsed.password is None):
            _ = parsed.port
            return value
    except ValueError:
        pass
    return None
