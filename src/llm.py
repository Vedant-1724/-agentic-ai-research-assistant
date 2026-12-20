
"""Google Gemini integration for the agentic AI workflow."""

from functools import lru_cache
from typing import Any

from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import Settings, get_settings


class LLMError(RuntimeError):
    """Raised when an LLM operation fails."""



def create_llm(
    settings: Settings | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a Gemini chat model using validated settings."""

    settings = settings or get_settings()

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key.get_secret_value(),
        temperature=None,
        timeout=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
        vertexai=False,
    )



@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    """Return a reusable Gemini model instance."""

    return create_llm()


def extract_text(response: AIMessage) -> str:
    """Extract visible text from an AI message."""

    content = response.content

    if isinstance(content, str):
        return content.strip()

    parts: list[str] = []

    if isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):
                if item.get("type") == "text":
                    text = item.get("text", "")

                    if isinstance(text, str):
                        parts.append(text)

    return "\n".join(parts).strip()


def invoke_llm(
    messages: Any,
    *,
    model: Any = None,
) -> AIMessage:
    """Invoke a plain or tool-bound model safely."""

    try:
        active_model = (
            model if model is not None else get_llm()
        )

        response = active_model.invoke(messages)

    except Exception as exc:
        raise LLMError(
            f"Gemini invocation failed: {type(exc).__name__}"
        ) from exc

    if not isinstance(response, AIMessage):
        raise LLMError(
            "Unexpected response type from Gemini."
        )

    return response


def get_token_usage(
    response: AIMessage,
) -> dict[str, int]:
    """Return standard token usage metrics."""

    usage = response.usage_metadata or {}

    return {
        "input_tokens": int(
            usage.get("input_tokens") or 0
        ),
        "output_tokens": int(
            usage.get("output_tokens") or 0
        ),
        "total_tokens": int(
            usage.get("total_tokens") or 0
        ),
    }
