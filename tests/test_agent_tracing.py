"""Offline integration checks using real LangGraph and injected test doubles."""
import json
from types import SimpleNamespace

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from pydantic import SecretStr

from src.agent.runner import run_agent
from src.agent.schemas import AgentInput
from src.observability.demo import run_demo
from src.prompts.variants import prompt_metadata
from src.agent.graph import BASELINE_PROMPT


@tool
def calculator(expression: str) -> dict:
    """Controlled calculator fixture."""
    return {"status": "success", "result": 391}


class Model:
    def __init__(self, responses):
        self.responses = iter(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        return item


def ai_call(expression="17*23", id="a", **kwargs):
    return AIMessage(content="", tool_calls=[{"name": "calculator",
                     "args": {"expression": expression}, "id": id, "type": "tool_call"}], **kwargs)


def run(tmp_path, responses, *, variant="baseline", steps=5, model=None, **kwargs):
    settings = SimpleNamespace(gemini_model="test-model", max_agent_steps=steps,
                               max_tool_calls=4, logs_dir=tmp_path,
                               google_api_key=SecretStr("local-test-secret-789"))
    return run_agent(AgentInput(query="private question", prompt_variant=variant),
                     settings=settings, model=Model(responses) if model is None else model,
                     tools={"calculator": calculator}, **kwargs)


def rows(tmp_path, response):
    path = tmp_path / "traces" / f"{response.run_id}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_default_trace_and_usage(tmp_path):
    usage = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    response = run(tmp_path, [ai_call(usage_metadata=usage), AIMessage(content="391")],
                   variant="customised")
    events = rows(tmp_path, response)
    assert response.status == "completed"
    assert [e["event"] for e in events] == [
        "run_started", "model_started", "model_finished", "tool_started",
        "tool_finished", "model_started", "model_finished", "run_finished"]
    assert [e["sequence"] for e in events] == list(range(1, 9))
    assert events[0]["prompt"] == prompt_metadata("customised", baseline_prompt=BASELINE_PROMPT)
    assert events[0]["model_mode"] == events[0]["tool_mode"] == "injected"
    assert events[2]["token_usage"] == usage
    assert events[-2]["token_usage"] is None
    assert events[-1]["reported_usage_steps"] == events[-1]["unknown_usage_steps"] == 1
    assert events[-1]["budget"] == response.budget.model_dump()
    assert events[-1]["token_usage"] == response.token_usage.model_dump()
    assert "private question" not in str(events)


def test_failed_continuation_records_status(tmp_path):
    failure = RuntimeError("provider payload must remain private")
    failure.code = 504
    response = run(tmp_path, [ai_call(), failure])
    events = rows(tmp_path, response)
    assert response.error.code == "MODEL_FAILURE"
    assert events[-2]["error"]["http_status"] == 504
    assert events[-2]["error"]["category"] == "timeout"
    assert events[-2]["token_usage"] is None
    assert events[-1]["error_code"] == "MODEL_FAILURE"
    assert any(e["event"] == "tool_finished" for e in events)
    assert "provider payload" not in str(events)


def test_budget_rejection(tmp_path):
    response = run(tmp_path, [ai_call()], steps=1)
    events = rows(tmp_path, response)
    assert response.status == "budget_exhausted"
    assert events[-2]["event"] == "tool_batch_rejected"
    assert not any(e["event"] == "tool_started" for e in events)


def test_trace_input_handling(tmp_path):
    response = run(tmp_path, [ai_call("local-test-secret-789"), AIMessage(content="private final")])
    events = rows(tmp_path, response)
    assert "local-test-secret-789" not in str(events)
    assert "private final" not in str(events)
    assert events[3]["arguments"]["expression"] == "[REDACTED]"
    response = run(tmp_path, [ai_call(), AIMessage(content="391")], trace_inputs=False)
    assert rows(tmp_path, response)[3]["arguments"]["expression"] == "[OMITTED]"


def test_trace_disabled(tmp_path):
    response = run(tmp_path, [AIMessage(content="hello")], trace_enabled=False)
    assert response.status == "completed"
    assert not (tmp_path / "traces").exists()


def test_trace_failure_does_not_fail_response(tmp_path):
    path = tmp_path / "occupied"
    path.write_text("keep", encoding="utf-8")
    response = run(tmp_path, [AIMessage(content="hello")], trace_dir=path)
    assert response.status == "completed" and path.read_text() == "keep"


def test_binding_failure(tmp_path):
    class Broken:
        def bind_tools(self, tools):
            raise RuntimeError("private binding")
    response = run(tmp_path, [], model=Broken())
    events = rows(tmp_path, response)
    assert response.error.code == "MODEL_BINDING"
    assert [e["event"] for e in events] == ["run_started", "model_binding_failed", "run_finished"]
    assert "private binding" not in str(events)


def test_dependent_demo(tmp_path):
    response = run_demo(tmp_path / "traces")
    assert response.status == "completed"
    records = response.tool_records
    assert [r.tool_name for r in records] == ["retrieve_documents", "calculator"]
    assert records[0].step < records[1].step
    assert records[1].arguments["expression"] == "4096*384*4/1048576"
    assert records[1].output["result"] == 6
    assert response.citations[0].document_id == "embeddings"
    events = rows(tmp_path, response)
    assert events[-1]["citation_ids"] == [response.citations[0].citation_id]
