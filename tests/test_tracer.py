"""Local tracing/dispatch tests, runnable under pytest or the standard library."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from src.agent.execution import dispatch_batch
from src.agent.schemas import ExecutionBudget
from src.observability.tracer import RunTrace, classify_error, configured_secrets


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def trace(self, **kwargs):
        return RunTrace(self.root, uuid4().hex, **kwargs)

    def rows(self, trace):
        return [json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()]

    def test_sequence_and_isolation(self):
        a, b = self.trace(), self.trace()
        a.emit("run_started")
        b.emit("run_started")
        a.emit("run_finished")
        self.assertEqual([r["sequence"] for r in self.rows(a)], [1, 2])
        self.assertEqual([r["sequence"] for r in self.rows(b)], [1])
        self.assertTrue(all(r["run_id"] == a.run_id for r in self.rows(a)))
        self.assertEqual(self.rows(a)[0]["schema_version"], 1)
        self.assertTrue(self.rows(a)[0]["timestamp"].endswith("+00:00"))

    def test_exclusive_creation(self):
        a = self.trace()
        a.emit("run_started")
        with self.assertLogs("src.observability.tracer", level="WARNING"):
            b = RunTrace(self.root, a.run_id)
        self.assertFalse(b.enabled)
        b.emit("run_finished")
        self.assertEqual(len(self.rows(a)), 1)

    def test_redaction_and_bounds(self):
        key = "custom-test-secret-0123456789"
        a = self.trace(secrets=(key,))
        a.emit("test", nested={"value": "credential " + key,
                               "other": "Bearer very-private-auth",
                               "long": "a" * 2000})
        row = self.rows(a)[0]
        self.assertNotIn(key, a.path.read_text())
        self.assertNotIn("very-private-auth", a.path.read_text())
        self.assertTrue(row["nested"]["long"].endswith("[TRUNCATED]"))

    def test_fields_and_opt_out(self):
        a = self.trace(include_inputs=False)
        args = {"query": "private question", "top_k": 3, "extra": "PRIVATE"}
        self.assertEqual(a.arguments("retrieve_documents", args),
                         {"query": "[OMITTED]", "top_k": 3})
        self.assertEqual(a.arguments("unknown", args), {})

    def test_disabled(self):
        a = RunTrace(None, uuid4().hex)
        a.emit("run_started")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_disk_failure(self):
        target = self.root / "file"
        target.write_text("keep", encoding="utf-8")
        with self.assertLogs("src.observability.tracer", level="WARNING") as logs:
            a = RunTrace(target, uuid4().hex)
        self.assertFalse(a.enabled)
        self.assertNotIn(str(target), str(logs.output))
        self.assertEqual(target.read_text(), "keep")

    def test_append_failure(self):
        a = self.trace()
        with patch.object(Path, "open", side_effect=OSError("private path")):
            with self.assertLogs("src.observability.tracer", level="WARNING") as logs:
                a.emit("event")
        self.assertFalse(a.enabled)
        self.assertNotIn("private path", str(logs.output))

    def test_known_secrets(self):
        from pydantic import SecretStr
        with patch.dict("os.environ", {"TAVILY_API_KEY": "test-env-secret"}):
            values = configured_secrets(SimpleNamespace(google_api_key=SecretStr("test-config-secret")))
        self.assertIn("test-env-secret", values)
        self.assertIn("test-config-secret", values)

    def test_error_chain(self):
        cause = RuntimeError("private provider payload")
        cause.code = 504
        outer = RuntimeError("wrapper")
        outer.__cause__ = cause
        self.assertEqual(classify_error(outer),
                         {"category": "timeout", "http_status": 504,
                          "potentially_retryable": True})
        self.assertNotIn("private", str(classify_error(cause)))

    def test_error_categories(self):
        for code, category in [(429, "rate_limit"), (401, "request_error"),
                               (503, "provider_error")]:
            err = RuntimeError()
            err.status_code = code
            self.assertEqual(classify_error(err)["category"], category)
        self.assertIsNone(classify_error(RuntimeError())["potentially_retryable"])
        self.assertEqual(classify_error(TimeoutError())["category"], "timeout")

    def test_dispatch_trace_and_rejected(self):
        a = self.trace()
        call = {"id": "a", "name": "calculator", "args": {"expression": "17*23"}}

        def invoke(args):
            self.assertEqual(self.rows(a)[-1]["event"], "tool_started")
            return {"status": "success", "result": 391, "expression": args["expression"]}
        budget = ExecutionBudget().consume_step()
        updated, records = dispatch_batch([call, {**call, "id": "b"}], [], budget,
                                           {"calculator": SimpleNamespace(invoke=invoke)}, trace=a)
        rows = self.rows(a)
        self.assertEqual([r["event"] for r in rows],
                         ["tool_started", "tool_finished", "tool_rejected"])
        self.assertEqual(rows[1]["output"]["result"], 391)
        self.assertEqual(rows[0]["arguments"], call["args"])
        self.assertEqual(updated.tool_calls_used, 1)
        self.assertEqual(records[1].status, "rejected")
        self.assertTrue(rows[0]["purpose"])

    def test_tool_error_omits_provider_details(self):
        a = self.trace()
        call = {"id": "a", "name": "web_search", "args": {"query": "public test"}}
        tool = SimpleNamespace(invoke=lambda args: {"status": "error",
                                                     "error": "raw private provider details"})
        dispatch_batch([call], [], ExecutionBudget().consume_step(), {"web_search": tool}, trace=a)
        self.assertEqual(self.rows(a)[-1]["status"], "error")
        self.assertNotIn("raw private provider details", a.path.read_text())

    def test_empty_retrieval(self):
        a = self.trace()
        call = {"id": "a", "name": "retrieve_documents", "args": {"query": "absent"}}
        tool = SimpleNamespace(invoke=lambda args: {"status": "success",
                                                     "result_count": 0, "results": []})
        dispatch_batch([call], [], ExecutionBudget().consume_step(), {"retrieve_documents": tool}, trace=a)
        self.assertEqual(self.rows(a)[-1]["output"],
                         {"status": "success", "result_count": 0, "citation_ids": []})


if __name__ == "__main__":
    unittest.main()
