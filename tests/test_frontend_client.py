"""Offline client tests with a local HTTP fixture; no Gemini or Tavily."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import URLError

from frontend.api_client import ApiClient, ApiError, MAX_RESPONSE_BYTES, display_markdown, safe_source_url

HEALTH = {"status":"ok","service":"TechMentor","api_version":"1.0.0"}
EVAL = {"benchmark_id":"techmentor-benchmark-v1","mode":"live_model_frozen_web",
        "baseline":{"planned":30,"passed":21,"failed":9,"pass_rate_percent":70.0,"model_failure_count":4},
        "customised":{"planned":30,"passed":27,"failed":3,"pass_rate_percent":90.0,"model_failure_count":0},
        "review_method":"AI-assisted rubric review"}


def answer(variant="customised", status="completed"):
    return {"run_id":"a"*32,"model_id":"test-model","prompt_variant":variant,"status":status,
            "answer":"Fixture result: 42" if status in ("completed","partial") else "",
            "sources":[],"actions":[{"tool_name":"calculator","step":1,"status":"success",
                "purpose":"Calculate","arguments":{"expression":"6*7"},"result":42,"result_count":None,
                "elapsed_seconds":0.001}],
            "budget":{"max_steps":10,"max_tool_calls":15,"steps_used":2,"tool_calls_used":1},
            "token_usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15},
            "error":None if status=="completed" else {"code":"MODEL_FAILURE","message":"Controlled failure"},
            "elapsed_seconds":0.1}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        self.respond()

    def do_POST(self):
        self.respond()

    def respond(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.server.received.append((self.command, self.path, json.loads(raw) if raw else None))
        status, headers, body = self.server.routes.get(self.path,(404,{},b""))
        self.send_response(status)
        for key,value in headers.items():
            self.send_header(key,value)
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestFrontendClient(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1",0),Handler)
        self.server.received = []
        self.server.routes = {}
        self.thread = Thread(target=self.server.serve_forever,kwargs={"poll_interval":0.03},daemon=True)
        self.thread.start()
        self.client = ApiClient(f"http://127.0.0.1:{self.server.server_port}")
        self.addCleanup(self.close_server)

    def close_server(self):
        self.server.shutdown()
        self.thread.join(2)
        self.server.server_close()

    def json_response(self,path,data,status=200,headers=None):
        self.server.routes[path]=(status,{"Content-Type":"application/json",**(headers or {})},
                                  json.dumps(data).encode())

    def test_health(self):
        self.json_response("/health",HEALTH)
        self.assertEqual(self.client.health().service,"TechMentor")
        self.assertEqual(self.server.received,[("GET","/health",None)])

    def test_health_wrong_service_or_missing_fields(self):
        for data in ({}, {**HEALTH,"service":"other"}):
            with self.subTest(data=data):
                self.json_response("/health",data)
                with self.assertRaises(ApiError):
                    self.client.health()

    def test_evaluation(self):
        self.json_response("/api/v1/evaluation",EVAL)
        result=self.client.evaluation()
        self.assertEqual(result.baseline.passed,21)
        self.assertEqual(result.customised.pass_rate_percent,90)

    def test_evaluation_inconsistent_total(self):
        bad={**EVAL,"customised":{**EVAL["customised"],"passed":30}}
        self.json_response("/api/v1/evaluation",bad)
        with self.assertRaisesRegex(ApiError,"inconsistent"):
            self.client.evaluation()

    def test_query_and_explicit_variant(self):
        self.json_response("/api/v1/ask",answer("baseline"))
        result=self.client.ask("  calculate 6*7  ","baseline")
        self.assertEqual(result.actions[0].result,42)
        self.assertEqual(self.server.received,[("POST","/api/v1/ask",
                                               {"query":"calculate 6*7","prompt_variant":"baseline"})])

    def test_default_and_terminal_states(self):
        for status in ("completed","partial","failed","budget_exhausted"):
            with self.subTest(status=status):
                self.json_response("/api/v1/ask",answer(status=status))
                result=self.client.ask("question")
                self.assertEqual(result.status,status)
                self.assertEqual(result.prompt_variant,"customised")

    def test_invalid_input_not_sent(self):
        for query,variant in [(" ","customised"),("a"*8001,"baseline"),("Q","unsupported")]:
            with self.subTest(variant=variant):
                with self.assertRaises(ApiError):
                    self.client.ask(query,variant)
        self.assertEqual(self.server.received,[])

    def test_mismatched_run(self):
        for bad in (answer("baseline"), {**answer(),"run_id":"invalid"}, {**answer(),"status":"failed"}):
            with self.subTest(bad=bad["run_id"]):
                self.json_response("/api/v1/ask",bad)
                with self.assertRaisesRegex(ApiError,"inconsistent"):
                    self.client.ask("question")

    def test_busy_and_server_errors_do_not_echo_body(self):
        for status in [422,503,500,504]:
            with self.subTest(status=status):
                self.json_response("/api/v1/ask",{"detail":"PRIVATE PROVIDER SECRET"},status)
                with self.assertRaises(ApiError) as err:
                    self.client.ask("question")
                self.assertNotIn("PRIVATE",str(err.exception))
        self.assertEqual(len(self.server.received),4)  # no automatic retries

    def test_redirect_blocked(self):
        self.json_response("/api/v1/ask",{},307,{"Location":self.client.base_url+"/unexpected"})
        with self.assertRaisesRegex(ApiError,"redirect"):
            self.client.ask("question")
        self.assertEqual(len(self.server.received),1)

    def test_invalid_json_content_and_size(self):
        for content_type,body in [("application/json",b"{not json"),
                                  ("text/html",b"bad"),
                                  ("application/json",b"x"*(MAX_RESPONSE_BYTES+1))]:
            with self.subTest(content_type=content_type,length=len(body)):
                self.server.routes["/health"]=(200,{"Content-Type":content_type},body)
                with self.assertRaises(ApiError):
                    self.client.health()

    def test_timeout_and_connection_failure(self):
        for exc in (TimeoutError("raw secret"),URLError("raw secret"),URLError(TimeoutError("raw secret"))):
            with self.subTest(error=type(exc).__name__):
                with patch.object(self.client._opener,"open",side_effect=exc):
                    with self.assertRaises(ApiError) as err:
                        self.client.ask("question")
                    self.assertNotIn("raw secret",str(err.exception))

    def test_base_url_and_safe_links(self):
        for url in ("https://127.0.0.1:8000","http://example.com:8000","http://127.0.0.1","http://user@127.0.0.1:8000",
                    "http://127.0.0.1:8000/path","http://127.0.0.1:8000?secret=x"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    ApiClient(url)
        self.assertEqual(safe_source_url("https://example.com/path"),"https://example.com/path")
        for url in (None,"javascript:alert(1)","https://user:pass@example.com","https://example.com:bad",
                    "https://example.com/a b","data:text/html,hi"):
            with self.subTest(url=url):
                self.assertIsNone(safe_source_url(url))

    def test_display_escape(self):
        rendered=display_markdown("**Answer** ![bad](https://example.com) <script>evil</script> [KB:abc]")
        self.assertIn("**Answer**",rendered)
        self.assertIn(r"\[bad\]",rendered)
        self.assertNotIn("<script>",rendered)
        self.assertIn(r"\[KB:abc\]",rendered)


    def test_display_preserves_latex_commands(self):
        equation = r"$$\text{F1} = \frac{2\times0.80\times0.60}{0.80+0.60}\approx0.6857$$"
        self.assertEqual(display_markdown(equation), equation)
        self.assertEqual(display_markdown(r"Inline $\text{Precision}=0.80$"),
                         r"Inline $\text{Precision}=0.80$")

    def test_display_normalises_preescaped_brackets(self):
        for prefix in ("", "\\", "\\\\", "\\\\\\"):
            authored = "!" + prefix + "[image](https://example.com/image.png)"
            self.assertEqual(display_markdown(authored),
                             r"!\[image\](https://example.com/image.png)")


if __name__=="__main__":
    unittest.main()
