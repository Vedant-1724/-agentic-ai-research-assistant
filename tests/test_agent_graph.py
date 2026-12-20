"""Real local LangGraph execution with deterministic model and tool doubles."""
from types import SimpleNamespace
import json
import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from src.agent.runner import run_agent
from src.agent.schemas import AgentInput, web_citation_id


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.history = []
        self.bound = []

    def bind_tools(self, tools):
        self.bound = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.history.append(list(messages))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def ai_call(id="a", name="calculator", args=None, **kwargs):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {"expression": "17*23"}, "id": id, "type": "tool_call"}], **kwargs)


def settings(steps=5, calls=4):
    return SimpleNamespace(gemini_model="test-model", max_agent_steps=steps, max_tool_calls=calls)


# Registry keys represent the real tool names; double names match when bound.
@tool
def calculator(expression: str) -> dict:
    """Return a deterministic calculator result."""
    return {"status": "success", "expression": expression, "result": 391}


@tool
def web_search(query: str, max_results: int = 5) -> dict:
    """Return a deterministic web passage."""
    return {"status": "success", "result_count": 1, "results": [
        {"url": "https://example.com", "title": "Source", "content": "Evidence."}]}


def run(responses, *, limits=None, registry=None):
    m = ScriptedModel(responses)
    r = run_agent(AgentInput(query="Test request"), settings=limits or settings(), model=m,
                  tools=registry or {"calculator": calculator, "web_search": web_search})
    return r, m


def test_direct_answer():
    r, m = run([AIMessage(content="Hello.")])
    assert r.status == "completed" and r.budget.steps_used == 1 and r.budget.tool_calls_used == 0
    assert isinstance(m.history[0][0], SystemMessage)


def test_calculator_roundtrip():
    first = ai_call(additional_kwargs={"opaque": "preserve"}, usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5})
    r, m = run([first, AIMessage(content="391", usage_metadata={"input_tokens": 4, "output_tokens": 1, "total_tokens": 5})])
    assert r.status == "completed" and r.answer == "391"
    assert r.budget.steps_used == 2 and r.budget.tool_calls_used == 1
    assert r.token_usage.total_tokens == 10 and r.tool_records[0].output["result"] == 391
    assert m.history[1][-2].additional_kwargs["opaque"] == "preserve"
    assert isinstance(m.history[1][-1], ToolMessage) and m.history[1][-1].tool_call_id == "a"
    assert "messages" not in r.model_dump()


def test_sequential_two_tools():
    cid = web_citation_id("https://example.com")
    r, m = run([ai_call(name="web_search", args={"query": "abc"}), ai_call(id="b"), AIMessage(content=f"391. [{cid}]")])
    assert r.status == "completed" and r.budget.steps_used == 3
    assert [t.tool_name for t in r.tool_records] == ["web_search", "calculator"]
    assert r.citations[0].citation_id == cid
    assert json.loads(m.history[1][-1].content)["evidence"][0]["citation_id"] == cid


def test_step_limit():
    r, m = run([ai_call()], limits=settings(steps=1))
    assert r.status == "budget_exhausted" and r.budget.tool_calls_used == 0 and len(m.history) == 1


def test_tool_limit():
    r, _ = run([ai_call(), ai_call(id="b", args={"expression": "2+3"})], limits=settings(calls=1))
    assert r.status == "budget_exhausted" and r.budget.tool_calls_used == 1 and len(r.tool_records) == 1


def test_repeated_call():
    r, _ = run([ai_call(), ai_call(id="b"), AIMessage(content="391")])
    assert r.status == "partial" and r.budget.tool_calls_used == 1
    assert [t.status for t in r.tool_records] == ["success", "rejected"]


def test_unknown_call():
    r, _ = run([ai_call(name="unknown"), AIMessage(content="Cannot execute.")])
    assert r.status == "partial" and r.budget.tool_calls_used == 0
    assert r.tool_records[0].status == "rejected"


def test_duplicate_id():
    r, _ = run([ai_call(), ai_call(args={"expression": "2+3"})])
    assert r.status == "failed" and r.error.code == "MODEL_PROTOCOL" and r.budget.tool_calls_used == 1


def test_provider_failure():
    r, _ = run([RuntimeError("secret provider data")])
    assert r.status == "failed" and r.budget.steps_used == 1 and "secret" not in r.model_dump_json()


def test_fabricated_citation():
    r, _ = run([AIMessage(content="Answer [KB:fake]")])
    assert r.status == "partial" and r.answer == "Answer" and r.citations == []


def test_customised_prompt_roundtrip():
    from src.agent.graph import BASELINE_PROMPT
    from src.prompts.variants import select_prompt

    model = ScriptedModel([ai_call(), AIMessage(content="391")])
    response = run_agent(AgentInput(query="Test", prompt_variant="customised"),
                         settings=settings(), model=model,
                         tools={"calculator": calculator})
    expected = select_prompt("customised", baseline_prompt=BASELINE_PROMPT)
    assert response.status == "completed" and response.prompt_variant == "customised"
    assert response.tool_records[0].output["result"] == 391
    assert len(model.history) == 2
    assert all(isinstance(history[0], SystemMessage) and history[0].content == expected
               for history in model.history)
    assert "TECHMENTOR SPECIALISATION" in expected
    assert model.bound == ["calculator"]


def test_baseline_prompt_unchanged():
    from src.agent.graph import BASELINE_PROMPT

    response, model = run([AIMessage(content="Hello.")])
    assert response.status == "completed" and response.prompt_variant == "baseline"
    assert model.history[0][0].content == BASELINE_PROMPT


def test_parallel_batch():
    response = AIMessage(content="", tool_calls=[
        {"name": "calculator", "args": {"expression": "17*23"}, "id": "a", "type": "tool_call"},
        {"name": "web_search", "args": {"query": "abc"}, "id": "b", "type": "tool_call"},
    ])
    cid = web_citation_id("https://example.com")
    r, m = run([response, AIMessage(content=f"391 [{cid}]")])
    assert r.status == "completed" and r.budget.steps_used == 2 and r.budget.tool_calls_used == 2
    assert [x.tool_call_id for x in m.history[1][-2:]] == ["a", "b"]


def test_actual_calculator_tool():
    from src.tools.calculator import calculator as actual_calculator
    r, _ = run([ai_call(), AIMessage(content="391")], registry={"calculator": actual_calculator})
    assert r.status == "completed" and r.tool_records[0].output["result"] == 391


def test_binding_failure():
    class BrokenModel:
        def bind_tools(self, tools):
            raise RuntimeError("private binding details")
    r = run_agent(AgentInput(query="Test"), settings=settings(), model=BrokenModel(),
                  tools={"calculator": calculator})
    assert r.status == "failed" and r.error.code == "MODEL_BINDING" and r.budget.steps_used == 0
    assert "private binding" not in r.model_dump_json()
