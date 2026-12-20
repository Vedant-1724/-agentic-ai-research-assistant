"""Run a reproducible evaluation or an offline harness smoke test."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from src.agent.schemas import AgentInput
from src.evaluation.dataset import BENCHMARK, ROOT, EvaluationCase, canonical_sha256, load_benchmark, read_json
from src.evaluation.fixtures import load_fixtures, search_fixture
from src.evaluation.reporting import create_review, read_checkpoints, summarize, write_json
from src.evaluation.scoring import inspect_trace, score_case
from src.observability.tracer import SECRET_PATTERN, configured_secrets

SOURCE_FILES = (
    "src/agent/graph.py", "src/agent/runner.py", "src/agent/execution.py",
    "src/agent/state.py", "src/agent/schemas.py", "src/prompts/variants.py",
    "src/llm.py", "src/config.py", "src/tools/calculator.py", "src/tools/retriever.py",
    "src/rag/retrieval.py", "src/rag/embeddings.py", "src/rag/vector_store.py",
    "src/rag/constants.py", "src/rag/chunking.py", "src/rag/corpus.py", "src/rag/ingestion.py",
    "src/observability/tracer.py", "src/evaluation/dataset.py", "src/evaluation/fixtures.py",
    "src/evaluation/scoring.py", "src/evaluation/reporting.py", "src/evaluation/runner.py",
    "requirements-lock.txt",
)


def safe_review_data(value, secrets):
    """Keep review evidence in private local reports, with best-effort key redaction."""
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
        return SECRET_PATTERN.sub("[REDACTED]", value)
    if isinstance(value, list):
        return [safe_review_data(v, secrets) for v in value]
    if isinstance(value, dict):
        return {safe_review_data(k, secrets): safe_review_data(v, secrets) for k, v in value.items()}
    return value


def source_fingerprints():
    return {name: hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in SOURCE_FILES}


def run_metadata(benchmark, variant, settings):
    from src.agent.graph import BASELINE_PROMPT
    from src.prompts.variants import prompt_metadata
    return {"mode": "live_model_frozen_web", "benchmark_id": benchmark.benchmark_id,
            "benchmark_sha256": canonical_sha256(read_json(BENCHMARK)),
            "corpus_sha256": benchmark.corpus_sha256, "fixture_sha256": benchmark.fixture_sha256,
            "model_id": settings.gemini_model,
            "prompt": prompt_metadata(variant, baseline_prompt=BASELINE_PROMPT),
            "max_agent_steps": settings.max_agent_steps, "max_tool_calls": settings.max_tool_calls,
            "runtime_settings": {name: getattr(settings, name) for name in (
                "gemini_timeout_seconds", "gemini_max_retries", "gemini_temperature",
                "embedding_model", "embedding_dimension", "chunk_size", "chunk_overlap", "retrieval_top_k")},
            "sources": source_fingerprints()}


def frozen_registry():
    from langchain_core.tools import tool
    from src.tools.calculator import calculator
    from src.tools.retriever import retrieve_documents
    catalog = load_fixtures()

    @tool
    def web_search(query: str, max_results: int = 5) -> dict:
        """Search frozen fictional benchmark sources. Include the named fixture entity."""
        return search_fixture(query, max_results, catalog=catalog)

    return {"calculator": calculator, "retrieve_documents": retrieve_documents, "web_search": web_search}


def evaluate_one(case, variant, settings, registry, directory, metadata, *, execute=None):
    if execute is None:
        from src.agent.runner import run_agent
        execute = run_agent
    start = perf_counter()
    row = {"case_id": case.case_id, "category": case.category,
           "query": case.query, "expected": case.expected.model_dump(),
           "evaluation_mode": metadata["mode"], "prompt_variant": variant}
    try:
        # Only the user query and chosen variant are given to the agent.
        response = execute(AgentInput(query=case.query, prompt_variant=variant),
                           settings=settings, tools=registry, trace_dir=directory / "traces")
        trace_path = directory / "traces" / f"{response.run_id}.jsonl"
        trace = inspect_trace(trace_path, response, prompt=metadata["prompt"], model_mode="configured")
        row.update(status=response.status, run_id=response.run_id,
                   trace_file=f"traces/{trace_path.name}", token_usage=response.token_usage.model_dump(),
                   usage_complete=(trace["valid"] and trace["unknown_usage_steps"] == 0 and
                                   response.budget.steps_used > 0),
                   score=score_case(case, response, trace, variant=variant, model_id=metadata["model_id"]),
                   response=safe_review_data(response.model_dump(), configured_secrets(settings)))
    except Exception as exc:
        row.update(status="execution_exception", exception_type=type(exc).__name__,
                   usage_complete=False, score={"checks": {}, "mechanical_pass": False,
                   "failure_reasons": ["execution_exception"], "model_failure": False,
                   "provider_diagnostic": None, "review_status": "not_eligible"})
    row["elapsed_seconds"] = round(perf_counter() - start, 3)
    return row


def refresh_report(directory, benchmark, manifest):
    rows = read_checkpoints(directory, benchmark)
    for row in rows.values():
        if (row.get("evaluation_mode") != manifest["mode"] or
                row.get("prompt_variant") != manifest["prompt"]["variant"]):
            raise ValueError("Checkpoint mode or prompt does not match its manifest.")
    review_path = directory / "review.json"
    previous = read_json(review_path) if review_path.exists() else {}
    # Keep edited reviews only if they still refer to the exact saved response.
    if set(previous) - set(rows):
        raise ValueError("Review contains unknown checkpoints.")
    for case_id, review in previous.items():
        if review.get("case_sha256") != canonical_sha256(rows[case_id]):
            raise ValueError("Review evidence changed; inspect the private checkpoint.")
    reviews = create_review(rows, previous)
    result = summarize(benchmark, rows, reviews)
    write_json(review_path, reviews)
    write_json(directory / "summary.json", {"metadata": manifest, "metrics": result})
    return result


def print_summary(metrics, directory):
    print("Attempted:", metrics["attempted"], "/", metrics["planned"])
    print("Mechanical passes:", metrics["mechanical_pass"])
    print("Reviewed passes:", metrics["passed"])
    print("Pending rubric reviews:", metrics["pending_review"])
    print("Model failures:", metrics["model_failure_count"])
    print("Not run:", metrics["not_run"])
    print("Verified pass rate:", metrics["pass_rate_percent"], "%")
    print("Final report:", metrics["final"])
    print("Private report directory:", directory)


def run_live(args):
    from src.config import get_settings
    settings = get_settings()
    benchmark = load_benchmark()
    manifest = run_metadata(benchmark, args.variant, settings)
    directory = (Path(args.run_dir).resolve() if args.run_dir else
                 Path(settings.logs_dir) / "evaluation" / f"{args.variant}-{uuid4().hex[:10]}")
    manifest_path = directory / "manifest.json"
    if args.resume:
        if not manifest_path.is_file() or read_json(manifest_path) != manifest:
            raise SystemExit("Cannot resume: run configuration or source fingerprints differ.")
    else:
        if directory.exists():
            raise SystemExit("Run directory exists. Use a new directory or --resume.")
        directory.mkdir(parents=True)
        write_json(manifest_path, manifest)
    registry = frozen_registry()
    completed = read_checkpoints(directory, benchmark)
    consecutive_failures = 0
    attempted = 0
    for case in benchmark.cases:
        if case.case_id in completed:
            continue
        row = evaluate_one(case, args.variant, settings, registry, directory, manifest)
        write_json(directory / "cases" / f"{case.case_id}.json", row)
        metrics = refresh_report(directory, benchmark, manifest)
        attempted += 1
        print(f"{case.case_id} | {row['status']} | "
              f"{'REVIEW PENDING' if row['score']['mechanical_pass'] else 'FAIL'} | "
              f"{row['elapsed_seconds']}s", flush=True)
        consecutive_failures = consecutive_failures + 1 if row["score"]["model_failure"] else 0
        if row["status"] == "execution_exception":
            print("Paused on unexpected local execution exception; check its checkpoint.")
            break
        if consecutive_failures >= 2:
            print("Paused after two consecutive model failures. Existing results are preserved.")
            break
        if args.max_cases is not None and attempted >= args.max_cases:
            break
    metrics = refresh_report(directory, benchmark, manifest)
    print_summary(metrics, directory)
    # An interrupted benchmark remains incomplete regardless of exit code.
    if metrics["not_run"]:
        print("Run incomplete. Resume only with the same configuration.")
        return 2
    return 0


def run_review(directory):
    benchmark = load_benchmark()
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    if manifest["benchmark_sha256"] != canonical_sha256(read_json(BENCHMARK)):
        raise SystemExit("Benchmark differs from the saved run.")
    metrics = refresh_report(directory, benchmark, manifest)
    print_summary(metrics, directory)
    return 0


def smoke():
    """Exercise real graph and calculator with one non-benchmark scripted case."""
    from langchain_core.messages import AIMessage, ToolMessage
    from src.agent.runner import run_agent
    from src.agent.graph import BASELINE_PROMPT
    from src.prompts.variants import prompt_metadata
    from src.tools.calculator import calculator
    import tempfile

    class Scripted:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            if not isinstance(messages[-1], ToolMessage):
                return AIMessage(content="", tool_calls=[{"name": "calculator",
                    "args": {"expression": "8*7"}, "id": "smoke-calc", "type": "tool_call"}])
            result = json.loads(messages[-1].content)["output"]["result"]
            return AIMessage(content=f"Result: {result:g}")

    case = EvaluationCase.model_validate({"case_id": "C99", "category": "calculator",
        "query": "Calculate eight times seven. End with Result: <number>.",
        "expected": {"statuses": ["completed"], "tool_stages": [[{"name": "calculator"}]],
                     "numeric": {"value": 56.0, "unit": "unitless", "gold_expression": "8*7"},
                     "rubric": ["The answer is 56."]}})
    settings = SimpleNamespace(gemini_model="scripted-evaluation-smoke", max_agent_steps=4, max_tool_calls=2)
    with tempfile.TemporaryDirectory() as temp:
        response = run_agent(AgentInput(query=case.query), settings=settings, model=Scripted(),
                             tools={"calculator": calculator}, trace_dir=temp)
        trace = inspect_trace(Path(temp) / f"{response.run_id}.jsonl", response,
                              prompt=prompt_metadata("baseline", baseline_prompt=BASELINE_PROMPT),
                              model_mode="injected")
        score = score_case(case, response, trace, variant="baseline", model_id=settings.gemini_model)
    print("OFFLINE HARNESS SMOKE | scripted model | real calculator | no benchmark cases")
    print("Answer:", response.answer)
    print("Checks:", json.dumps(score["checks"], sort_keys=True))
    if not score["mechanical_pass"] or score["review_status"] != "pending":
        raise SystemExit("Evaluation harness smoke failed.")
    print("Stage 14 evaluation harness smoke: PASSED")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--review", action="store_true")
    parser.add_argument("--variant", choices=["baseline", "customised"], default="baseline")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-cases", type=int)
    args = parser.parse_args()
    if args.max_cases is not None and not 1 <= args.max_cases <= 30:
        parser.error("--max-cases must be between 1 and 30.")
    if (args.resume or args.max_cases is not None) and not args.live:
        parser.error("--resume and --max-cases require --live.")
    if args.review:
        if not args.run_dir:
            parser.error("--review needs --run-dir.")
        return run_review(args.run_dir)
    if args.live:
        if args.resume and not args.run_dir:
            parser.error("--resume needs --run-dir.")
        return run_live(args)
    return smoke()


if __name__ == "__main__":
    raise SystemExit(main())
