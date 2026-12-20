"""Development integration checks with an injected model and local real tools.

No Gemini or Tavily requests. These are scripted development checks, excluded
from the scored benchmark. Web search uses a synthetic fixture.
"""
import json
import math
import re
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.agent.runner import run_agent
from src.agent.schemas import AgentInput
from src.config import get_settings
from src.tools.calculator import calculator
from src.tools.retriever import retrieve_documents

F1_QUERY = "How is F1 score calculated using precision and recall?"
EMPTY_QUERY = "Which ingredients are used in mango ice cream?"
FORMULA = re.compile(r"F1\s*=\s*(2\s*\*\s*precision\s*\*\s*recall\s*/\s*\(precision\s*\+\s*recall\))",
                     re.IGNORECASE)
CASES = [
    ("M01", "calculator", "Calculate 37 * 19 + 8.", "baseline", "completed"),
    ("M02", "rag", F1_QUERY, "customised", "completed"),
    ("M03", "dependent", "Find the F1 formula and compute it for precision 0.80 and recall 0.60.",
     "customised", "completed"),
    ("M04", "empty", EMPTY_QUERY, "baseline", "completed"),
    ("M05", "error", "Evaluate 1 / 0 and explain the outcome.", "customised", "partial"),
    ("M06", "web_fixture", "What value is recorded in the controlled demonstration source?",
     "baseline", "completed"),
]


@tool
def web_search(query: str, max_results: int = 5) -> dict:
    """Return a synthetic external-search fixture. No network access."""
    return {"status": "success", "result_count": 1, "results": [
        {"title": "Synthetic Stage 12 source", "url": "https://example.com/stage12-fixture",
         "content": "The synthetic demonstration records 120 batches."}
    ]}


def call(name, arguments, call_id):
    return AIMessage(content="", tool_calls=[{
        "name": name, "args": arguments, "id": call_id, "type": "tool_call"
    }])


class DevelopmentModel:
    """Read actual tool messages and execute the scenario's scripted decisions."""

    def __init__(self, scenario):
        self.scenario = scenario
        self.citation = None

    def bind_tools(self, tools):
        self.registry = {t.name for t in tools}
        return self

    def invoke(self, messages):
        last = messages[-1]
        case = self.scenario
        if not isinstance(last, ToolMessage):
            if case in {"calculator", "error"}:
                expression = "37*19+8" if case == "calculator" else "1/0"
                return call("calculator", {"expression": expression}, "calculate")
            if case == "web_fixture":
                return call("web_search", {"query": "controlled demonstration value"}, "web")
            query = EMPTY_QUERY if case == "empty" else F1_QUERY
            return call("retrieve_documents", {"query": query, "top_k": 3}, "retrieve")

        payload = json.loads(last.content)
        output, evidence = payload["output"], payload["evidence"]
        if output["status"] != "success":
            return AIMessage(content="The tool failed. I cannot report a numerical or retrieved result.")
        if last.tool_call_id == "web":
            if not evidence:
                return AIMessage(content="The controlled fixture returned no evidence.")
            note = evidence[0]
            return AIMessage(content=f"{note['content']} [{note['citation_id']}]")
        if last.tool_call_id == "retrieve":
            if not evidence:
                return AIMessage(content="No sufficiently similar local notes were found.")
            if case == "empty":
                return AIMessage(content="Unexpected local evidence returned.")
            for note in evidence:
                match = FORMULA.search(note["content"])
                if note["document_id"] == "classification_metrics" and match:
                    self.citation = note["citation_id"]
                    formula = match.group(1)
                    if case == "rag":
                        return AIMessage(content=f"F1 = {formula}. [{self.citation}]")
                    expression = re.sub(r"\bprecision\b", "0.80", formula, flags=re.I)
                    expression = re.sub(r"\brecall\b", "0.60", expression, flags=re.I)
                    return call("calculator", {"expression": expression}, "calculate")
            return AIMessage(content="The required formula was absent from the retrieved evidence.")
        value = output["result"]
        suffix = f" [{self.citation}]" if self.citation else ""
        return AIMessage(content=f"Result: {value:.12g}.{suffix}")


def close(value, expected):
    return type(value) in (int, float) and math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9)


def validate_trace(path, response):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        return False
    finished = [r for r in rows if r["event"] in {"tool_finished", "tool_rejected"}]
    starts = [r for r in rows if r["event"] == "tool_started"]
    model_starts = [r for r in rows if r["event"] == "model_started"]
    terminal = rows[-1]
    return (
        all(row["run_id"] == response.run_id for row in rows)
        and [r["sequence"] for r in rows] == list(range(1, len(rows) + 1))
        and rows[0]["event"] == "run_started" and rows[0]["model_mode"] == "injected"
        and rows[0]["prompt"]["variant"] == response.prompt_variant
        and len(model_starts) == response.budget.steps_used
        and len(starts) == response.budget.tool_calls_used
        and [(r["tool_name"], r["step"], r["status"]) for r in finished] ==
            [(r.tool_name, r.step, r.status) for r in response.tool_records]
        and all(r["purpose"] and "arguments" in r and "output" in r for r in finished)
        and terminal["event"] == "run_finished" and terminal["status"] == response.status
        and terminal["budget"] == response.budget.model_dump()
        and terminal["citation_ids"] == [c.citation_id for c in response.citations]
    )


def verify(scenario, response, expected_status, trace_path):
    records = response.tool_records
    by_name = {r.tool_name: r for r in records}
    calc = by_name.get("calculator")
    retrieved = by_name.get("retrieve_documents")
    web = by_name.get("web_search")
    checks = {"terminal_status": response.status == expected_status,
              "trace_consistency": validate_trace(trace_path, response)}
    if scenario == "calculator":
        checks["calculation"] = (len(records) == 1 and calc is not None and
                                  calc.status == "success" and close(calc.output.get("result"), 711)
                                  and "711" in response.answer)
    elif scenario in {"rag", "dependent"}:
        checks["actual_note_citation"] = bool(retrieved and retrieved.status == "success" and
            any(c.document_id == "classification_metrics" and FORMULA.search(c.content)
                for c in response.citations))
        if scenario == "rag":
            checks["formula_answer"] = bool(len(records) == 1 and FORMULA.search(response.answer))
        else:
            checks["ordered_dependency"] = bool(
                len(records) == 2 and retrieved and calc and retrieved.step < calc.step
                and [r.tool_name for r in records] == ["retrieve_documents", "calculator"])
            checks["numerical_result"] = bool(calc and calc.status == "success" and
                close(calc.output.get("result"), 2 * .8 * .6 / (.8 + .6))
                and "0.6857142857" in response.answer)
    elif scenario == "empty":
        checks["no_local_evidence"] = bool(len(records) == 1 and retrieved and
            retrieved.status == "success" and retrieved.output["result_count"] == 0
            and not response.citations and "No sufficiently similar" in response.answer)
    elif scenario == "error":
        checks["calculator_error"] = bool(len(records) == 1 and calc and calc.status == "error"
            and response.error and response.error.code == "TOOL_ISSUES"
            and "cannot report" in response.answer)
    else:
        checks["fixture_citation"] = bool(len(records) == 1 and web and web.status == "success"
            and "120 batches" in response.answer and
            any(c.source_url == "https://example.com/stage12-fixture" for c in response.citations))
    return checks


def main():
    settings = get_settings()
    logs = Path(settings.logs_dir)
    trace_dir = logs / "traces"
    print("STAGE 12A DEVELOPMENT CHECKS")
    print("Scripted model | real local calculator/retriever | synthetic web fixture")
    report = []
    for case_id, scenario, query, variant, expected_status in CASES:
        start = perf_counter()
        row = {"case_id": case_id, "scenario": scenario, "prompt_variant": variant,
               "expected_status": expected_status, "passed": False}
        try:
            response = run_agent(AgentInput(query=query, prompt_variant=variant),
                settings=settings, model=DevelopmentModel(scenario),
                tools={"calculator": calculator, "retrieve_documents": retrieve_documents,
                       "web_search": web_search}, trace_dir=trace_dir)
            path = trace_dir / f"{response.run_id}.jsonl"
            row.update(run_id=response.run_id, status=response.status, answer=response.answer,
                       error_code=response.error.code if response.error else None,
                       tools=[{"name": r.tool_name, "step": r.step, "status": r.status}
                              for r in response.tool_records],
                       citation_ids=[c.citation_id for c in response.citations], trace_file=path.name)
            row["checks"] = verify(scenario, response, expected_status, path)
            row["passed"] = all(row["checks"].values())
        except Exception as exc:
            row["exception_type"] = type(exc).__name__
        row["elapsed_seconds"] = round(perf_counter() - start, 3)
        report.append(row)
        print(f"{case_id} | {scenario} | {'PASS' if row['passed'] else 'FAIL'} | "
              f"{row.get('status', 'exception')} | {row['elapsed_seconds']}s")
        print(" ", row.get("answer", row.get("exception_type", "")))
        print("  Tools:", row.get("tools", []), "Trace:", row.get("trace_file", "missing"))
        if not row["passed"]:
            print("  Checks:", row.get("checks", {}), "Error:", row.get("error_code"))
    passed = sum(row["passed"] for row in report)
    logs.mkdir(parents=True, exist_ok=True)
    output = logs / f"stage12a-development-{uuid4().hex[:12]}.json"
    output.write_text(json.dumps({"mode": "scripted_development", "passed": passed,
        "total": len(report), "cases": report}, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Development checks: {passed}/{len(report)}")
    print("Report:", output)
    if passed != len(report):
        raise SystemExit(1)
    print("STAGE 12A OFFLINE MANUAL VERIFICATION PASSED")


if __name__ == "__main__":
    main()
