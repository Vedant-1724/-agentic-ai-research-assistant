import json
import pytest

from src.agent.execution import ProtocolError, dispatch_batch, finalize_answer, tool_payload
from src.agent.schemas import BudgetExceeded, ExecutionBudget, web_citation_id


class Tool:
    def __init__(self, result=None, error=False):
        self.result = result if result is not None else {"status": "success", "result": 391}
        self.error = error
        self.calls = []

    def invoke(self, args):
        self.calls.append(args)
        if self.error:
            raise RuntimeError("PRIVATE provider details")
        return self.result


def call(id="a", name="calculator", args=None):
    return {"id": id, "name": name, "args": {"expression": "17*23"} if args is None else args}


def budget(steps=3, calls=3):
    return ExecutionBudget(max_steps=steps, max_tool_calls=calls).consume_step()


def test_success():
    t = Tool()
    b, records = dispatch_batch([call()], [], budget(), {"calculator": t})
    assert b.tool_calls_used == 1 and records[0].output["result"] == 391
    assert t.calls == [{"expression": "17*23"}]
    assert records[0].step == 1 and records[0].status == "success"


@pytest.mark.parametrize("name,args", [
    ("unknown", {}), ("calculator", {}), ("calculator", {"expression": 4}),
    ("calculator", {"expression": " "}), ("calculator", {"expression": "x"*501}),
    ("calculator", {"expression": "2", "unexpected": 1}),
    ("web_search", {"query": "abc", "max_results": True}),
    ("retrieve_documents", {"query": "abc", "top_k": 21}),
    ("retrieve_documents", {"query": "abc", "top_k": "3"}),
])
def test_rejected(name, args):
    t = Tool()
    b, records = dispatch_batch([call(name=name, args=args)], [], budget(), {name: t})
    assert b.tool_calls_used == 0 and records[0].status == "rejected" and not t.calls


@pytest.mark.parametrize("bad", [
    [], [call(id="")], [call(id=" a")], [call(name="")],
    [call(args=[])], [call(args={"expression": float("nan")})],
    [call(), call()], [None],
])
def test_invalid_batch(bad):
    t = Tool()
    with pytest.raises(ProtocolError):
        dispatch_batch(bad, [], budget(), {"calculator": t})
    assert not t.calls


def test_budget_atomic():
    t = Tool()
    with pytest.raises(BudgetExceeded):
        dispatch_batch([call(), call(id="b", args={"expression": "2+3"})], [], budget(calls=1), {"calculator": t})
    assert not t.calls


def test_no_followup_step():
    t = Tool()
    with pytest.raises(BudgetExceeded):
        dispatch_batch([call()], [], budget(steps=1), {"calculator": t})
    assert not t.calls


def test_repeated_requests():
    t = Tool()
    b, records = dispatch_batch([call(), call(id="b")], [], budget(), {"calculator": t})
    assert [r.status for r in records] == ["success", "rejected"]
    b, more = dispatch_batch([call(id="c")], records, b.consume_step(), {"calculator": t})
    assert more[0].status == "rejected" and b.tool_calls_used == 1 and len(t.calls) == 1


def test_duplicate_previous_id():
    t = Tool()
    b, records = dispatch_batch([call()], [], budget(), {"calculator": t})
    with pytest.raises(ProtocolError):
        dispatch_batch([call(args={"expression": "1+2"})], records, b.consume_step(), {"calculator": t})
    assert len(t.calls) == 1


@pytest.mark.parametrize("tool", [Tool(error=True), Tool({"status": "unknown"}),
    Tool({"status": "success", "result": True}), Tool({"status": "success", "result": float("inf")}),
    Tool({"status": "error"})])
def test_failed_attempt_counts(tool):
    b, records = dispatch_batch([call()], [], budget(), {"calculator": tool})
    assert b.tool_calls_used == 1 and records[0].status == "error"
    assert "PRIVATE" not in tool_payload(records[0])


def test_explicit_tool_error():
    t = Tool({"status": "error", "error": "Division by zero."})
    b, records = dispatch_batch([call()], [], budget(), {"calculator": t})
    assert b.tool_calls_used == 1 and records[0].output == t.result


def web_records():
    t = Tool({"status": "success", "result_count": 1, "results": [
        {"url": "https://example.com", "title": "Source", "content": "Evidence."}]})
    return dispatch_batch([call(name="web_search", args={"query": "abc"})], [], budget(), {"web_search": t})[1]


def test_web_handles():
    r = web_records()[0]
    p = json.loads(tool_payload(r))
    assert p["output"] == r.output
    assert p["evidence"][0]["citation_id"] == web_citation_id("https://example.com")
    assert "evidence" not in r.output


def test_malformed_evidence():
    t = Tool({"status": "success", "result_count": 1, "results": []})
    b, r = dispatch_batch([call(name="web_search", args={"query": "abc"})], [], budget(), {"web_search": t})
    assert b.tool_calls_used == 1 and r[0].status == "error"


def test_valid_citations():
    cid = web_citation_id("https://example.com")
    result = finalize_answer(f"Answer [{cid}] [{cid}]", web_records())
    assert result["status"] == "completed" and result["selected_citation_ids"] == [cid]


def test_unknown_citation():
    result = finalize_answer("Answer [KB:fake]", web_records())
    assert result["status"] == "partial" and result["error"].code == "INVALID_CITATION"
    assert result["answer"] == "Answer" and result["selected_citation_ids"] == []


def test_missing_citation():
    result = finalize_answer("Answer", web_records())
    assert result["status"] == "partial" and result["error"].code == "MISSING_CITATION"


@pytest.mark.parametrize("text", ["", "  ", "[KB:fake]"])
def test_no_answer(text):
    assert finalize_answer(text, [])["status"] == "failed"


def test_plain_answer():
    assert finalize_answer("391", [])["status"] == "completed"


def test_answer_after_tool_failure():
    _, records = dispatch_batch([call()], [], budget(), {"calculator": Tool(error=True)})
    result = finalize_answer("Unable to calculate reliably.", records)
    assert result["status"] == "partial" and result["error"].code == "TOOL_ISSUES"
