"""Offline HTTP tests against real FastAPI and the existing agent contracts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient
from src.agent.schemas import AgentError, AgentResponse, ExecutionBudget, TokenUsage, ToolCallRecord, citations_from_record
from src.api.main import create_app

SECRET = "configured-secret-value-123"


def sample_response(request, *, status="completed", with_sources=False):
    if status == "failed":
        return AgentResponse(run_id=uuid4().hex, model_id="test-model",
                             prompt_variant=request.prompt_variant, status=status, budget=ExecutionBudget(),
                             token_usage=TokenUsage(), error=AgentError(code="MODEL_FAILURE", message=SECRET))
    calculator = ToolCallRecord(tool_call_id="private-id", tool_name="calculator", step=2 if with_sources else 1,
                                arguments={"expression": "17*23", "unknown": SECRET},
                                status="success", purpose=SECRET,
                                output={"status": "success", "result": 391, "private_output": SECRET},
                                elapsed_seconds=0.001)
    records = [calculator]
    citations = []
    if with_sources:
        web = ToolCallRecord(tool_call_id="private-web-id", tool_name="web_search", step=1,
                             arguments={"query": f"search {SECRET}", "max_results": 1},
                             status="success", purpose=SECRET,
                             output={"status": "success", "result_count": 1, "results": [{
                                 "title": f"Example {SECRET}", "url": "https://example.com/?secret=" + SECRET,
                                 "content": "private excerpt " + SECRET,
                             }]})
        records = [web, calculator]
        citations = citations_from_record(web)
    return AgentResponse(
        run_id=uuid4().hex, model_id="test-model", prompt_variant=request.prompt_variant, status=status,
        answer=f"Result: 391. {SECRET}" + (f" [{citations[0].citation_id}]" if citations else ""),
        budget=ExecutionBudget(steps_used=len(records)+1, tool_calls_used=len(records)),
        token_usage=TokenUsage(input_tokens=10, output_tokens=15, total_tokens=25),
        tool_records=records, citations=citations,
        error=AgentError(code="INVALID_CITATION", message=SECRET) if status=="partial" else None,
    )


def fake_execute(request):
    return sample_response(request), (SECRET,)


def client_for(executor=fake_execute, **kwargs):
    return TestClient(create_app(executor, **kwargs), base_url="http://127.0.0.1")


class TestAPI(unittest.TestCase):
    def test_health_is_offline(self):
        with client_for(lambda request: self.fail("Must not run agent")) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"status":"ok","service":"TechMentor","api_version":"1.0.0"})

    def test_default_customised_request_and_projection(self):
        with client_for() as client:
            response = client.post("/api/v1/ask", json={"query":"  calculate 17*23  "})
        data=response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["prompt_variant"], "customised")
        self.assertEqual(data["status"], "completed")
        self.assertEqual(data["actions"][0]["result"], 391)
        self.assertEqual(data["actions"][0]["arguments"], {"expression":"17*23"})
        self.assertNotIn(SECRET, response.text)
        self.assertNotIn("private-id", response.text)
        self.assertNotIn("private_output", response.text)
        self.assertNotIn("tool_records", data)
        self.assertIsNone(data["error"])

    def test_explicit_baseline_and_stripped_query(self):
        seen=[]
        def execute(request):
            seen.append(request.query)
            return fake_execute(request)
        with client_for(execute) as client:
            result=client.post("/api/v1/ask", json={"query":"  baseline question  ", "prompt_variant":"baseline"})
        self.assertEqual(result.json()["prompt_variant"], "baseline")
        self.assertEqual(seen, ["baseline question"])

    def test_sources_redacted_without_raw_excerpts(self):
        with client_for(lambda r: (sample_response(r, with_sources=True), (SECRET,))) as client:
            response=client.post("/api/v1/ask",json={"query":"research and calculate"})
        self.assertEqual(response.status_code,200)
        result=response.json()
        self.assertEqual([a["tool_name"] for a in result["actions"]], ["web_search","calculator"])
        self.assertEqual(result["actions"][0]["result_count"],1)
        self.assertIsNone(result["sources"][0]["source_url"])
        self.assertNotIn("private excerpt",response.text)
        self.assertNotIn(SECRET,response.text)
        self.assertIn(result["sources"][0]["citation_id"], result["answer"])

    def test_partial_run_keeps_safe_answer(self):
        with client_for(lambda r: (sample_response(r,status="partial"), (SECRET,))) as client:
            response=client.post("/api/v1/ask",json={"query":"question"})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["status"],"partial")
        self.assertEqual(response.json()["error"]["code"],"INVALID_CITATION")
        self.assertNotIn(SECRET,response.text)

    def test_failed_run_is_structured_not_false_success(self):
        with client_for(lambda r: (sample_response(r,status="failed"), (SECRET,))) as client:
            response=client.post("/api/v1/ask",json={"query":"question"})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["status"],"failed")
        self.assertEqual(response.json()["error"]["code"],"MODEL_FAILURE")
        self.assertEqual(response.json()["answer"],"")
        self.assertNotIn(SECRET,response.text)

    def test_invalid_bodies_never_invoke_agent_or_echo_input(self):
        payloads=[{}, {"query":""}, {"query":" "}, {"query":"x"*8001},
                  {"query":123}, {"query":"question","prompt_variant":SECRET},
                  {"query":"question","unexpected":SECRET}]
        with client_for(lambda r: self.fail("Invalid input must not invoke agent")) as client:
            for body in payloads:
                with self.subTest(body_type=type(body).__name__):
                    response=client.post("/api/v1/ask",json=body)
                    self.assertEqual(response.status_code,422)
                    self.assertNotIn(SECRET,response.text)
            response=client.post("/api/v1/ask",content="not-json",headers={"Content-Type":"application/json"})
            self.assertEqual(response.status_code,422)

    def test_exception_is_generic_and_lock_is_released(self):
        calls=[]
        def execute(request):
            calls.append(request)
            if len(calls)==1: raise RuntimeError(SECRET)
            return fake_execute(request)
        with client_for(execute) as client:
            first=client.post("/api/v1/ask",json={"query":"question"})
            second=client.post("/api/v1/ask",json={"query":"question"})
        self.assertEqual(first.status_code,500)
        self.assertNotIn(SECRET,first.text)
        self.assertEqual(second.status_code,200)

    def test_one_active_run(self):
        entered, release = Event(), Event()
        responses=[]
        def execute(request):
            entered.set()
            if not release.wait(5): raise RuntimeError("Test synchronization timeout")
            return fake_execute(request)
        with client_for(execute) as client:
            thread=Thread(target=lambda: responses.append(client.post("/api/v1/ask",json={"query":"first"})))
            thread.start()
            try:
                self.assertTrue(entered.wait(5))
                busy=client.post("/api/v1/ask",json={"query":"second"})
                self.assertEqual(busy.status_code,503)
                self.assertEqual(busy.headers["Retry-After"],"10")
                self.assertEqual(client.get("/health").status_code,200)
            finally:
                release.set()
                thread.join(10)
            self.assertFalse(thread.is_alive())
            self.assertEqual(responses[0].status_code,200)
            self.assertEqual(client.post("/api/v1/ask",json={"query":"third"}).status_code,200)

    def test_untrusted_host_rejected(self):
        with client_for() as client:
            self.assertEqual(client.get("/health",headers={"Host":"not-local.example"}).status_code,400)

    def test_openapi_schema(self):
        with client_for() as client:
            paths=client.get("/openapi.json").json()["paths"]
        self.assertIn("/api/v1/ask",paths)
        self.assertIn("/api/v1/evaluation",paths)
        self.assertIn("/health",paths)

    def test_missing_or_invalid_evaluation(self):
        with TemporaryDirectory() as directory:
            with client_for(evaluation_dir=Path(directory)) as client:
                self.assertEqual(client.get("/api/v1/evaluation").status_code,503)
                (Path(directory)/"baseline_summary.json").write_text("{}",encoding="utf-8")
                self.assertEqual(client.get("/api/v1/evaluation").status_code,503)

    def test_evaluation_projection_and_mismatch(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            for variant, count in [("baseline",21),("customised",27)]:
                report={"metadata":{"benchmark_id":"techmentor-benchmark-v1","mode":"live_model_frozen_web",
                                    "prompt":{"variant":variant},"benchmark_sha256":"a","fixture_sha256":"b",
                                    "corpus_sha256":"c","model_id":"test","private":SECRET},
                        "metrics":{"planned":30,"attempted":30,"passed":count,"failed":30-count,
                                   "pending_review":0,"not_run":0,"final":True,
                                   "pass_rate_percent":float(count/30*100),
                                   "model_failure_count":4 if variant=="baseline" else 0}}
                (root/f"{variant}_summary.json").write_text(json.dumps(report),encoding="utf-8")
            with client_for(evaluation_dir=root) as client:
                response=client.get("/api/v1/evaluation")
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.json()["baseline"]["pass_rate_percent"],70)
                self.assertEqual(response.json()["customised"]["pass_rate_percent"],90)
                self.assertNotIn(SECRET,response.text)
                path=root/"customised_summary.json"
                report=json.loads(path.read_text())
                report["metadata"]["model_id"]="different"
                path.write_text(json.dumps(report),encoding="utf-8")
                self.assertEqual(client.get("/api/v1/evaluation").status_code,503)


if __name__ == "__main__":
    unittest.main()
