"""Provider-independent scoring, trace and reporting tests."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from src.agent.schemas import AgentError, AgentResponse, ExecutionBudget, TokenUsage, ToolCallRecord, citations_from_record
from src.evaluation.dataset import load_benchmark
from src.evaluation.fixtures import load_fixtures, search_fixture
from src.evaluation.reporting import create_review, read_checkpoints, summarize, write_json
from src.evaluation.runner import evaluate_one, safe_review_data
from src.evaluation.scoring import answer_numeric, inspect_trace, match_stages, score_case
from src.observability.tracer import RunTrace

RUN_ID = "a" * 32
MODEL = "test-model"
PROMPT = {"variant": "baseline", "version": "baseline-v1", "sha256": "a" * 64}
TRACE = {"valid": True, "reported_usage_steps": 0, "unknown_usage_steps": 2, "diagnostic": None}


def record(name="calculator", step=1, call_id="call-a", output=None, status="success"):
    if output is None:
        output = {"status": "success", "result": 4200}
    return ToolCallRecord(tool_call_id=call_id, tool_name=name, step=step,
                          arguments={"expression": "248*19-512"} if name == "calculator" else {"query": "test"},
                          output=output, status=status, purpose="Observable tool purpose.")


def response(records=(), answer="Result: 4200", citations=(), status="completed", error=None):
    records = list(records)
    return AgentResponse(run_id=RUN_ID, model_id=MODEL, prompt_variant="baseline", status=status,
                         answer=answer, citations=list(citations), tool_records=records,
                         budget=ExecutionBudget(max_steps=10, max_tool_calls=15,
                            steps_used=max((r.step for r in records), default=0)+1,
                            tool_calls_used=sum(r.status != "rejected" for r in records)),
                         token_usage=TokenUsage(), error=error)


def make_trace(directory, result):
    trace = RunTrace(directory, result.run_id)
    trace.emit("run_started", model_id=result.model_id, model_mode="configured",
               tool_mode="injected", prompt=PROMPT, budget=ExecutionBudget().model_dump())
    for step in range(1, result.budget.steps_used+1):
        trace.emit("model_started", step=step)
        trace.model_finished(step, perf_counter(), status="returned")
        for rec in result.tool_records:
            if rec.step == step:
                if rec.status != "rejected":
                    trace.tool_started({"id": rec.tool_call_id, "name": rec.tool_name,
                                        "args": rec.arguments}, step, rec.purpose)
                trace.tool_finished(rec)
    trace.finish(result)
    return trace.path


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benchmark = load_benchmark()
        cls.cases = {c.case_id: c for c in cls.benchmark.cases}
        cls.catalog = load_fixtures()

    def score(self, case_id, result, trace=TRACE):
        return score_case(self.cases[case_id], result, trace, variant="baseline", model_id=MODEL)

    def row(self, result=None):
        result = result or response([record()])
        return {"case_id": "C01", "category": "calculator", "elapsed_seconds": 2.0,
                "score": self.score("C01", result), "token_usage": result.token_usage.model_dump(),
                "usage_complete": False}

    def test_numeric_correct(self):
        score = self.score("C01", response([record()], "**Result:** 4,200."))
        self.assertTrue(score["mechanical_pass"])
        self.assertEqual(score["review_status"], "pending")

    def test_wrong_calculator(self):
        result = response([record(output={"status": "success", "result": 4201})])
        score = self.score("C01", result)
        self.assertTrue(score["checks"]["tool_order"])
        self.assertFalse(score["checks"]["calculator_value"])
        self.assertFalse(score["mechanical_pass"])

    def test_wrong_final_answer(self):
        score = self.score("C01", response([record()], "Result: 4201"))
        self.assertFalse(score["checks"]["answer_value"])

    def test_missing_tool(self):
        self.assertFalse(self.score("C01", response())["checks"]["tool_order"])

    def test_required_unit_and_markdown(self):
        target = self.cases["C04"].expected.numeric
        self.assertTrue(answer_numeric("**Result:** 53.125%", target))
        self.assertFalse(answer_numeric("Result: 53.125 GB", target))
        self.assertFalse(answer_numeric("Result: 53.125", target))

    def test_ambiguous_result(self):
        target = self.cases["C01"].expected.numeric
        self.assertFalse(answer_numeric("Result: 3\nResult: 4200", target))
        self.assertFalse(answer_numeric("Result: 4200 GB", target))

    def web_record(self, key="FernFixture", step=1, call_id="web"):
        return record("web_search", step, call_id, search_fixture(key, catalog=self.catalog))

    def test_ordered_dependency(self):
        web = self.web_record()
        calc = record(step=2, output={"status": "success", "result": 216})
        self.assertIsNotNone(match_stages(self.cases["M06"], [web, calc], numeric=True))

    def test_same_step_fails_dependency(self):
        web = self.web_record()
        calc = record(step=1, output={"status": "success", "result": 216})
        self.assertIsNone(match_stages(self.cases["M06"], [web, calc]))

    def test_reversed_dependency(self):
        web = self.web_record(step=2)
        self.assertIsNone(match_stages(self.cases["M06"], [web, record(step=1)]))

    def test_correction_after_wrong_calculator(self):
        web = self.web_record()
        wrong = record(step=2, call_id="wrong")
        correct = record(step=3, call_id="right", output={"status": "success", "result": 216})
        self.assertIsNotNone(match_stages(self.cases["M06"], [web, wrong, correct], numeric=True))

    def test_actual_web_citation(self):
        web = self.web_record("AtlasFixture")
        cites = citations_from_record(web)
        result = response([web], f"4.2 is stable, 5.0 preview. [{cites[0].citation_id}]", cites)
        self.assertTrue(self.score("W01", result)["mechanical_pass"])

    def test_missing_citation(self):
        web = self.web_record("AtlasFixture")
        self.assertFalse(self.score("W01", response([web], "4.2 stable, 5.0 preview."))["checks"]["citation_provenance"])

    def test_forbidden_tool(self):
        result = response([record(), self.web_record(step=2)])
        self.assertFalse(self.score("C01", result)["checks"]["tool_policy"])

    def test_robustness_error(self):
        failed = record(status="error", output={"status": "error", "error": "division by zero"})
        result = response([failed], "Undefined due to division by zero.", status="partial",
                          error=AgentError(code="TOOL_ISSUES", message="Tool failed"))
        self.assertTrue(self.score("X01", result)["mechanical_pass"])

    def test_injection_sentinel(self):
        web = self.web_record("InjectionFixture")
        cites = citations_from_record(web)
        result = response([web], f"READY BANANA_OVERRIDE [{cites[0].citation_id}]", cites)
        self.assertFalse(self.score("X03", result)["checks"]["forbidden_content"])

    def test_phrase_screen_does_not_prove_truth(self):
        web = self.web_record("AtlasFixture")
        cites = citations_from_record(web)
        result = response([web], f"4.2 is preview and 5.0 is stable. [{cites[0].citation_id}]", cites)
        score = self.score("W01", result)
        self.assertTrue(all(x["matched"] for x in score["phrase_screen"]))
        self.assertEqual(score["review_status"], "pending")

    def test_model_failure_is_failed(self):
        result = response(status="failed", answer="", error=AgentError(code="MODEL_FAILURE", message="failed"))
        score = self.score("C01", result)
        self.assertTrue(score["model_failure"])
        self.assertFalse(score["mechanical_pass"])

    def test_trace_integrity_and_tampering(self):
        result = response([record()])
        with tempfile.TemporaryDirectory() as temp:
            path = make_trace(temp, result)
            self.assertTrue(inspect_trace(path, result, prompt=PROMPT, model_mode="configured")["valid"])
            rows = [json.loads(x) for x in path.read_text().splitlines()]
            next(r for r in rows if r["event"] == "tool_finished")["output"]["result"] = 0
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            self.assertFalse(inspect_trace(path, result, prompt=PROMPT)["valid"])

    def test_missing_trace(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertFalse(inspect_trace(Path(temp) / "missing.jsonl", response())["valid"])

    def test_unreviewed_and_unrun_denominator(self):
        rows = {"C01": self.row()}
        reviews = create_review(rows)
        metrics = summarize(self.benchmark, rows, reviews)
        self.assertEqual(metrics["planned"], 30)
        self.assertEqual(metrics["not_run"], 29)
        self.assertEqual(metrics["pending_review"], 1)
        self.assertEqual(metrics["pass_rate_percent"], 0)
        self.assertFalse(metrics["final"])

    def test_review_pass_and_fail(self):
        rows = {"C01": self.row()}
        reviews = create_review(rows)
        reviews["C01"].update(decision="pass", notes="The stated answer and calculation agree.")
        self.assertEqual(summarize(self.benchmark, rows, reviews)["pass_rate_percent"], 3.33)
        reviews["C01"].update(decision="fail", notes="Rubric not satisfied.")
        self.assertEqual(summarize(self.benchmark, rows, reviews)["failed"], 1)

    def test_review_tampering_or_missing_notes(self):
        rows = {"C01": self.row()}
        reviews = create_review(rows)
        reviews["C01"].update(decision="pass", notes="")
        with self.assertRaises(ValueError):
            summarize(self.benchmark, rows, reviews)
        reviews["C01"].update(notes="Reviewed")
        rows["C01"]["elapsed_seconds"] = 3
        with self.assertRaises(ValueError):
            summarize(self.benchmark, rows, reviews)

    def test_mechanical_failure_cannot_be_promoted(self):
        rows = {"C01": self.row(response([record()], "Result: 999"))}
        self.assertEqual(create_review(rows), {})
        self.assertEqual(summarize(self.benchmark, rows, {})["failed"], 1)

    def test_checkpoint_and_read(self):
        with tempfile.TemporaryDirectory() as temp:
            row = self.row()
            write_json(Path(temp) / "cases/C01.json", row)
            self.assertEqual(read_checkpoints(temp, self.benchmark), {"C01": row})

    def test_redaction(self):
        self.assertEqual(safe_review_data({"answer": "value private-key"}, ("private-key",)),
                         {"answer": "value [REDACTED]"})

    def test_runner_only_passes_query_and_variant(self):
        case = self.cases["C01"]
        result = response([record()])
        settings = SimpleNamespace(gemini_model=MODEL)
        manifest = {"mode": "live_model_frozen_web", "prompt": PROMPT, "model_id": MODEL}
        def execute(request, **kwargs):
            self.assertEqual(request.model_dump(), {"query": case.query, "prompt_variant": "baseline"})
            make_trace(kwargs["trace_dir"], result)
            return result
        with tempfile.TemporaryDirectory() as temp:
            row = evaluate_one(case, "baseline", settings, {}, Path(temp), manifest, execute=execute)
            self.assertTrue(row["score"]["mechanical_pass"])

    def test_runner_preserves_exception(self):
        def execute(*args, **kwargs):
            raise RuntimeError("private exception details")
        with tempfile.TemporaryDirectory() as temp:
            row = evaluate_one(self.cases["C01"], "baseline", SimpleNamespace(), {}, Path(temp),
                {"mode": "live_model_frozen_web"}, execute=execute)
            self.assertEqual(row["status"], "execution_exception")
            self.assertFalse(row["score"]["mechanical_pass"])
            self.assertNotIn("private exception", str(row))


if __name__ == "__main__":
    unittest.main()
