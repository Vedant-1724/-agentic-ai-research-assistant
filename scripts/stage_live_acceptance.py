"""Single real-model development acceptance check; excluded from the benchmark.

Run from the project root as: python -m scripts.stage_live_acceptance
Use --model <account-available-model-id> for a deliberate alternative.
Runtime overrides affect only this process; .env and code remain unchanged.
"""
import argparse
import math
import os
from pathlib import Path
import re
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

QUERY = (
    "Using only our local project notes, find the formula for the F1 score. "
    "Calculate the F1 score when precision is 0.80 and recall is 0.60. "
    "Show the formula, substitute the values, and cite the actual supporting "
    "passage using its square-bracket citation ID. On a separate line give "
    "Result: <number> as a fraction rounded to at least four decimal places. "
    "Do not use external web search."
)
EXPECTED = 2 * 0.80 * 0.60 / (0.80 + 0.60)
FORMULA = re.compile(
    r"F1\s*=\s*2\s*\*\s*precision\s*\*\s*recall\s*/\s*"
    r"\(precision\s*\+\s*recall\)", re.I
)
VARIANT = "customised"


def checks_for_response(response, trace_valid, model_id, configured_tools):
    from src.agent.schemas import citations_from_record
    from src.evaluation.scoring import answer_numeric

    records = response.tool_records
    selected = {citation.citation_id for citation in response.citations
                if citation.document_id == "classification_metrics"
                and FORMULA.search(citation.content)
                and f"[{citation.citation_id}]" in response.answer}
    # Only citations present in an earlier successful retrieval can establish
    # the evidence side of the ordered workflow.
    retrieval_steps = [
        record.step for record in records
        if record.tool_name == "retrieve_documents"
        and record.status == "success"
        and any(c.citation_id in selected for c in citations_from_record(record))
    ]
    calc_steps = [
        record.step for record in records
        if record.tool_name == "calculator" and record.status == "success"
        and type(record.output.get("result")) in (int, float)
        and math.isclose(record.output["result"], EXPECTED, rel_tol=1e-8, abs_tol=1e-8)
    ]
    target = SimpleNamespace(value=EXPECTED, abs_tolerance=0.00005,
                             rel_tolerance=0.0, unit="unitless")
    return {
        "completed": response.status == "completed",
        "model_identity": response.model_id == model_id and response.prompt_variant == VARIANT,
        "configured_tools": configured_tools,
        "actual_cited_formula": bool(retrieval_steps),
        "correct_calculator_value": bool(calc_steps),
        "retrieval_precedes_calculation": any(r < c for r in retrieval_steps for c in calc_steps),
        "correct_answer_value": answer_numeric(response.answer, target),
        "only_successful_local_tools": bool(records) and all(
            r.status == "success" and r.tool_name in {"retrieve_documents", "calculator"}
            for r in records
        ),
        "trace_integrity": trace_valid,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Explicit alternate model ID; default uses existing .env.")
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--retries", type=int, default=1)
    args = parser.parse_args()
    if not 30 <= args.timeout <= 180 or not 0 <= args.retries <= 2:
        parser.error("Use timeout 30-180 seconds and 0-2 retries.")
    # Apply before importing application configuration. These are diagnostic
    # overrides, not permanent settings changes. Keep the probe bounded.
    os.environ["GEMINI_TIMEOUT_SECONDS"] = str(args.timeout)
    os.environ["GEMINI_MAX_RETRIES"] = str(args.retries)
    os.environ["MAX_AGENT_STEPS"] = "5"
    os.environ["MAX_TOOL_CALLS"] = "5"
    if args.model:
        os.environ["GEMINI_MODEL"] = args.model

    from src.config import get_settings
    from src.agent.graph import BASELINE_PROMPT
    from src.agent.runner import run_agent
    from src.agent.schemas import AgentInput
    from src.evaluation.reporting import write_json
    from src.evaluation.runner import safe_review_data
    from src.evaluation.scoring import inspect_trace
    from src.observability.tracer import classify_error, configured_secrets
    from src.prompts.variants import prompt_metadata

    settings = get_settings()
    logs = Path(settings.logs_dir)
    trace_dir = logs / "traces"
    output_path = logs / f"stage09b-12b-live-{uuid4().hex[:12]}.json"
    prompt = prompt_metadata(VARIANT, baseline_prompt=BASELINE_PROMPT)
    report = {
        "mode": "live_model_real_tools_development_only",
        "query": QUERY, "expected_f1": EXPECTED,
        "model_id": settings.gemini_model, "prompt": prompt,
        "timeout_seconds": settings.gemini_timeout_seconds,
        "max_retries": settings.gemini_max_retries,
        "max_agent_steps": settings.max_agent_steps,
        "max_tool_calls": settings.max_tool_calls,
        "passed": False,
    }
    start = perf_counter()
    print("LIVE ACCEPTANCE | configured Gemini | real tools | no benchmark cases", flush=True)
    print("Model:", settings.gemini_model, flush=True)
    print("Timeout/retries:", settings.gemini_timeout_seconds, settings.gemini_max_retries, flush=True)
    print("Budget (model steps/tool calls):", settings.max_agent_steps, settings.max_tool_calls, flush=True)
    try:
        # Fail before starting paid requests if the expected index is absent.
        if not (Path(settings.chroma_db_dir) / "chroma.sqlite3").is_file():
            raise RuntimeError("Knowledge index missing.")
        # No model or tool injection. The agent decides the calls itself.
        response = run_agent(AgentInput(query=QUERY, prompt_variant=VARIANT),
                             settings=settings, trace_dir=trace_dir)
        path = trace_dir / f"{response.run_id}.jsonl"
        trace = inspect_trace(path, response, prompt=prompt, model_mode="configured")
        configured_tools = False
        if trace["valid"]:
            import json
            with path.open(encoding="utf-8") as stream:
                configured_tools = json.loads(next(stream)).get("tool_mode") == "configured"
        report.update(
            status=response.status, trace_file=path.name,
            trace=trace, response=response.model_dump(),
            checks=checks_for_response(response, trace["valid"], settings.gemini_model, configured_tools),
        )
        report["passed"] = all(report["checks"].values())
    except Exception as exc:
        report.update(status="execution_exception", exception_type=type(exc).__name__,
                      diagnostic=classify_error(exc))
    report["elapsed_seconds"] = round(perf_counter() - start, 3)
    safe = safe_review_data(report, configured_secrets(settings))
    write_json(output_path, safe)
    print("Status:", safe["status"])
    if "response" in safe:
        print("Answer:", safe["response"]["answer"])
        print("Terminal error:", safe["response"]["error"])
        for record in safe["response"]["tool_records"]:
            print(f"Step {record['step']} | {record['tool_name']} | {record['status']}")
            print("  Input:", record["arguments"])
            print("  Purpose:", record["purpose"])
            print("  Result:", record["output"].get("result", record["output"].get("result_count")))
        print("Trace:", safe["trace_file"])
        print("Provider diagnostic:", safe["trace"]["diagnostic"])
        for name, outcome in safe["checks"].items():
            print(f"{'PASS' if outcome else 'FAIL'} | {name}")
    else:
        print("Exception:", safe.get("exception_type"))
        print("Diagnostic:", safe.get("diagnostic"))
    print("Elapsed seconds:", safe["elapsed_seconds"])
    print("Report:", output_path)
    print("LIVE ACCEPTANCE:", "PASSED" if safe["passed"] else "FAILED")
    return 0 if safe["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
