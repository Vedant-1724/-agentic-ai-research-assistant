"""Offline contracts; no provider or tool dependencies needed."""
import json

import pytest
from pydantic import ValidationError

from src.agent.schemas import (
    AgentError, AgentInput, AgentResponse, BudgetExceeded, Citation,
    ExecutionBudget, TokenUsage, ToolCallRecord, citations_from_record,
    web_citation_id,
)

pytestmark = pytest.mark.unit


def record(**updates):
    data = dict(tool_call_id="call-1", tool_name="calculator", step=1,
                arguments={"expression": "17 * 23"}, status="success",
                output={"status": "success", "result": 391},
                purpose="Calculate the requested product.", elapsed_seconds=0.01)
    return ToolCallRecord(**(data | updates))


def local_record():
    return record(tool_name="retrieve_documents", arguments={"query": "RAG"},
                  output={"status": "success", "result_count": 1, "results": [{
                      "citation_id": "KB:rag-1", "title": "RAG architecture",
                      "source_type": "curated_note", "source_url": "https://example.com/rag",
                      "source_url_role": "further_reading", "document_id": "rag",
                      "chunk_id": "rag-1", "content": "Retrieve evidence before generation.",
                      "distance": 0.2, "rank": 1}]})


def web_record():
    return record(tool_name="web_search", arguments={"query": "documentation"},
                  output={"status": "success", "result_count": 1, "results": [{
                      "title": "Documentation", "url": "https://example.com/docs",
                      "content": "Retrieved text.", "score": 0.9}]})


def response(**updates):
    data = dict(run_id="run-1", model_id="gemini-3.6-flash", prompt_variant="baseline",
                status="completed", answer="391", budget=ExecutionBudget(steps_used=2, tool_calls_used=1),
                token_usage=TokenUsage(), tool_records=[record()])
    return AgentResponse(**(data | updates))


def test_input_cleaning():
    assert AgentInput(query="  explain RAG  ").query == "explain RAG"
    assert AgentInput(query="hello").prompt_variant == "baseline"


@pytest.mark.parametrize("query", ["", "  ", None, 123, "x" * 8001])
def test_invalid_query(query):
    with pytest.raises(ValidationError):
        AgentInput(query=query)


@pytest.mark.parametrize("extra", [{"prompt_variant": "unknown"}, {"api_key": "not-allowed"}])
def test_invalid_input_options(extra):
    with pytest.raises(ValidationError):
        AgentInput(query="hello", **extra)


def test_budget_boundaries():
    initial = ExecutionBudget(max_steps=1, max_tool_calls=2)
    current = initial.consume_step().consume_tool_calls(2)
    assert initial.steps_used == initial.tool_calls_used == 0
    assert current.remaining_steps == current.remaining_tool_calls == 0
    with pytest.raises(BudgetExceeded):
        current.consume_step()
    with pytest.raises(BudgetExceeded):
        current.consume_tool_calls()


@pytest.mark.parametrize("data", [{"max_steps": 0}, {"max_steps": 51}, {"max_tool_calls": 101},
                                  {"steps_used": 11}, {"tool_calls_used": 16}, {"steps_used": -1},
                                  {"max_steps": True}])
def test_invalid_budget(data):
    with pytest.raises(ValidationError):
        ExecutionBudget(**data)


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_invalid_reservation(count):
    with pytest.raises(ValueError):
        ExecutionBudget().consume_tool_calls(count)


def test_usage_accumulation():
    first = TokenUsage(input_tokens=4, output_tokens=3, total_tokens=8)
    second = TokenUsage(input_tokens=5, output_tokens=2, total_tokens=7)
    assert first.accumulate(second).model_dump() == dict(input_tokens=9, output_tokens=5, total_tokens=15)
    assert first.total_tokens == 8


@pytest.mark.parametrize("value", [-1, True, "3"])
def test_invalid_usage(value):
    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=value)


def test_record_serialization():
    item = record()
    assert ToolCallRecord.model_validate_json(item.model_dump_json()) == item
    assert json.loads(item.model_dump_json())["output"]["result"] == 391


@pytest.mark.parametrize("updates", [
    {"tool_call_id": ""}, {"step": 0}, {"elapsed_seconds": -1.0},
    {"elapsed_seconds": float("inf")}, {"status": "error"},
    {"status": "error", "output": {"status": "error"}},
    {"arguments": {"bad": float("nan")}}, {"output": {"status": "success", "bad": object()}},
    {"purpose": " "},
])
def test_invalid_record(updates):
    with pytest.raises(ValidationError):
        record(**updates)


def test_non_evidence_records():
    assert citations_from_record(record()) == []
    for status in ("error", "rejected"):
        assert citations_from_record(record(tool_name="web_search", status=status,
                                            output={"status": "error", "error": "Unavailable"})) == []


def test_local_citation():
    citation, = citations_from_record(local_record())
    assert citation.citation_id == "KB:rag-1"
    assert citation.source_type == "curated_note"
    assert citation.source_url_role == "further_reading"


def test_web_citation():
    citation, = citations_from_record(web_record())
    assert citation.citation_id == web_citation_id("https://example.com/docs")
    assert citation.source_url_role == "retrieved_source"
    assert citation.document_id is None


@pytest.mark.parametrize("url", ["file:///tmp/file", "https://", "https://user:pass@example.com",
                                 "https://bad host.com", "https://example.com:bad", "https://[broken"])
def test_invalid_url(url):
    with pytest.raises(ValueError):
        web_citation_id(url)


@pytest.mark.parametrize("updates", [{"citation_id": "KB:wrong"}, {"document_id": None},
                                     {"source_url_role": "retrieved_source"}, {"source_type": "web"}])
def test_invalid_local_provenance(updates):
    data = citations_from_record(local_record())[0].model_dump()
    with pytest.raises(ValidationError):
        Citation.model_validate(data | updates)


@pytest.mark.parametrize("result", [{"result_count": 2, "results": []},
                                    {"result_count": True, "results": [{}]},
                                    {"result_count": 1, "results": [None]},
                                    {"result_count": 1, "results": [{"url": None}]}])
def test_malformed_evidence(result):
    with pytest.raises(ValueError):
        citations_from_record(record(tool_name="web_search", output={"status": "success", **result}))


def test_empty_and_duplicate_evidence():
    assert citations_from_record(record(tool_name="web_search", output={"status": "success", "result_count": 0, "results": []})) == []
    item = web_record().output["results"][0]
    with pytest.raises(ValueError):
        citations_from_record(record(tool_name="web_search", output={"status": "success", "result_count": 2, "results": [item, item]}))


def test_response_serialization():
    result = response()
    assert AgentResponse.model_validate_json(result.model_dump_json()) == result
    assert "messages" not in result.model_dump()


def test_response_citations():
    local = local_record()
    result = response(tool_records=[local], citations=citations_from_record(local))
    assert result.citations[0].citation_id == "KB:rag-1"


def test_rejected_tool_not_counted():
    rejected = record(tool_call_id="rejected", status="rejected", tool_name="unknown",
                      output={"status": "error", "error": "Unknown tool"})
    assert response(tool_records=[record(), rejected]).budget.tool_calls_used == 1


@pytest.mark.parametrize("status", ["failed", "budget_exhausted", "partial"])
def test_noncompleted_result(status):
    assert response(status=status, error=AgentError(code="TEST", message="Controlled failure")).status == status


@pytest.mark.parametrize("updates", [
    {"status": "running"}, {"answer": " "}, {"status": "failed"},
    {"error": AgentError(code="ERROR", message="Unexpected")},
    {"tool_records": []}, {"tool_records": [record(), record()]},
    {"tool_records": [record(step=3)]}, {"citations": citations_from_record(local_record())},
    {"tool_records": [local_record()], "citations": citations_from_record(local_record()) * 2},
])
def test_invalid_response(updates):
    with pytest.raises(ValidationError):
        response(**updates)
