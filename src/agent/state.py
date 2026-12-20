"""Internal LangGraph state; never serialize the full native message history to logs."""
from typing import Annotated, Any
from typing_extensions import TypedDict
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages

from src.agent.schemas import (
    AgentError, AgentInput, AgentResponse, AgentStatus, ExecutionBudget,
    TokenUsage, ToolCallRecord,
)


class AgentState(TypedDict):
    # Only messages have a merging reducer. All other fields use replacement.
    messages: Annotated[list[BaseMessage], add_messages]
    run_id: str
    model_id: str
    request: AgentInput
    status: AgentStatus
    budget: ExecutionBudget
    token_usage: TokenUsage
    tool_records: list[ToolCallRecord]
    selected_citation_ids: list[str]
    answer: str
    error: AgentError | None


def initialize_state(request: AgentInput, *, settings: Any = None) -> AgentState:
    """Create independent state for one request; no model/tool invocation."""
    if not isinstance(request, AgentInput):
        raise TypeError("Expected validated AgentInput.")
    if settings is None:
        from src.config import get_settings
        settings = get_settings()
    return {
        "messages": [HumanMessage(content=request.query)],
        "run_id": uuid4().hex,
        "model_id": settings.gemini_model,
        "request": request,
        "status": "running",
        "budget": ExecutionBudget(max_steps=settings.max_agent_steps,
                                  max_tool_calls=settings.max_tool_calls),
        "token_usage": TokenUsage(),
        "tool_records": [],
        "selected_citation_ids": [],
        "answer": "",
        "error": None,
    }


def build_response(state: AgentState) -> AgentResponse:
    """Export terminal state without dumping raw provider messages or metadata."""
    from src.agent.schemas import citations_from_record

    if state["status"] == "running":
        raise ValueError("Cannot export a running agent as a terminal response.")
    evidence = {}
    for record in state["tool_records"]:
        for citation in citations_from_record(record):
            # Use the first observed excerpt if the URL is retrieved more than once.
            evidence.setdefault(citation.citation_id, citation)
    selected = state["selected_citation_ids"]
    if len(set(selected)) != len(selected) or any(cid not in evidence for cid in selected):
        raise ValueError("Invalid selected citation IDs.")
    return AgentResponse(
        run_id=state["run_id"], model_id=state["model_id"],
        prompt_variant=state["request"].prompt_variant, status=state["status"],
        answer=state["answer"], budget=state["budget"], token_usage=state["token_usage"],
        tool_records=state["tool_records"], citations=[evidence[cid] for cid in selected],
        error=state["error"],
    )
