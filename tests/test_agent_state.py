"""Real LangChain/LangGraph contracts; no live APIs or GPU required."""
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END

from src.agent.schemas import AgentError, AgentInput, ToolCallRecord, web_citation_id
from src.agent.state import AgentState, build_response, initialize_state

pytestmark = pytest.mark.unit


@pytest.fixture
def settings():
    return SimpleNamespace(gemini_model="gemini-3.6-flash", max_agent_steps=3, max_tool_calls=4)


def test_initial_state(settings):
    state = initialize_state(AgentInput(query="  explain RAG  "), settings=settings)
    assert isinstance(state["messages"][0], HumanMessage)
    assert state["messages"][0].content == "explain RAG"
    assert state["status"] == "running"
    assert state["model_id"] == settings.gemini_model
    assert state["budget"].max_steps == 3
    assert state["budget"].max_tool_calls == 4
    assert state["budget"].steps_used == state["budget"].tool_calls_used == 0
    assert state["token_usage"].total_tokens == 0


def test_independent_runs(settings):
    request = AgentInput(query="hello")
    first = initialize_state(request, settings=settings)
    second = initialize_state(request, settings=settings)
    first["messages"].append(HumanMessage(content="another"))
    first["selected_citation_ids"].append("KB:test")
    assert first["run_id"] != second["run_id"]
    assert len(second["messages"]) == 1
    assert not second["selected_citation_ids"]
    assert first["tool_records"] is not second["tool_records"]


def test_unvalidated_request(settings):
    with pytest.raises(TypeError):
        initialize_state({"query": "hello"}, settings=settings)


def test_running_not_exportable(settings):
    with pytest.raises(ValueError):
        build_response(initialize_state(AgentInput(query="hello"), settings=settings))


def test_terminal_export(settings):
    state = initialize_state(AgentInput(query="hello", prompt_variant="customised"), settings=settings)
    state["messages"].append(AIMessage(content="Hello", additional_kwargs={"opaque_provider_data": "PRIVATE_TEST_MARKER"}))
    state.update(status="completed", answer="Hello")
    result = build_response(state)
    assert result.prompt_variant == "customised"
    assert result.answer == "Hello"
    assert "PRIVATE_TEST_MARKER" not in result.model_dump_json()
    assert "messages" not in result.model_dump()


def test_failed_export(settings):
    state = initialize_state(AgentInput(query="hello"), settings=settings)
    state.update(status="failed", error=AgentError(code="LLM_ERROR", message="Provider unavailable", retryable=True))
    assert build_response(state).error.retryable


def test_selected_web_citation(settings):
    state = initialize_state(AgentInput(query="docs"), settings=settings)
    url = "https://example.com/docs"
    record = ToolCallRecord(tool_call_id="call-1", tool_name="web_search", step=1,
                            arguments={"query": "docs"}, status="success", purpose="Search documentation.",
                            output={"status": "success", "result_count": 1,
                                    "results": [{"title": "Docs", "url": url, "content": "A passage."}]})
    state.update(status="completed", answer="A passage.",
                 budget=state["budget"].consume_step().consume_tool_calls(),
                 tool_records=[record], selected_citation_ids=[web_citation_id(url)])
    assert build_response(state).citations[0].source_url == url
    state["selected_citation_ids"] = ["WEB:fake"]
    with pytest.raises(ValueError):
        build_response(state)
    state["selected_citation_ids"] = [web_citation_id(url)] * 2
    with pytest.raises(ValueError):
        build_response(state)


@pytest.mark.integration
def test_graph_message_round_trip(settings):
    """Prove native messages survive a real reducer/graph round trip."""
    initial = initialize_state(AgentInput(query="17 * 23"), settings=settings)
    original = AIMessage(id="ai-1", content="", tool_calls=[{
        "name": "calculator", "args": {"expression": "17 * 23"}, "id": "call-1"}],
        additional_kwargs={"opaque_provider_data": "KEEP_FOR_PROTOCOL"})

    def model_node(state):
        return {"messages": [original], "budget": state["budget"].consume_step()}

    def tool_node(state):
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        assert last.additional_kwargs["opaque_provider_data"] == "KEEP_FOR_PROTOCOL"
        assert last.tool_calls[0]["id"] == "call-1"
        return {"messages": [ToolMessage(content='{"status":"success","result":391}',
                                        tool_call_id="call-1", id="tool-1")],
                "budget": state["budget"].consume_tool_calls(),
                "tool_records": [ToolCallRecord(tool_call_id="call-1", tool_name="calculator",
                    step=1, arguments={"expression": "17 * 23"}, status="success",
                    output={"status": "success", "result": 391}, purpose="Calculate product.")]}

    def finish_node(state):
        return {"messages": [AIMessage(content="391", id="ai-2")],
                "budget": state["budget"].consume_step(), "status": "completed", "answer": "391"}

    builder = StateGraph(AgentState)
    builder.add_node("model", model_node)
    builder.add_node("tool", tool_node)
    builder.add_node("finish", finish_node)
    builder.add_edge(START, "model")
    builder.add_edge("model", "tool")
    builder.add_edge("tool", "finish")
    builder.add_edge("finish", END)
    final = builder.compile().invoke(initial)
    assert len(final["messages"]) == 4
    assert final["messages"][1].additional_kwargs == original.additional_kwargs
    assert final["messages"][2].tool_call_id == "call-1"
    assert final["budget"].steps_used == 2
    assert final["budget"].tool_calls_used == 1
    result = build_response(final)
    assert result.answer == "391"
    assert "KEEP_FOR_PROTOCOL" not in result.model_dump_json()
