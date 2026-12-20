"""HTTP-boundary development smoke checks; default is fully offline."""
import argparse
import math
from pathlib import Path

from fastapi.testclient import TestClient
from src.api.main import create_app
from src.observability.tracer import configured_secrets

DEPENDENT_QUERY = (
    "Using our local technical notes, retrieve the F1 score formula and then "
    "calculate it for precision 0.80 and recall 0.60. Cite the supporting local "
    "note. Show the substitution and end with Result: followed by the number."
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)
    print(f"PASS | {message}")


def check_dependent(data):
    require(data["status"] == "completed", "completed dependent workflow")
    require(data["prompt_variant"] == "customised", "customised prompt selected")
    actions = data["actions"]
    retrieved = [a for a in actions if a["tool_name"] == "retrieve_documents" and a["status"] == "success"]
    calculated = [a for a in actions if a["tool_name"] == "calculator" and a["status"] == "success"]
    require(any(r["step"] < c["step"] for r in retrieved for c in calculated),
            "retrieval precedes calculation")
    require(any(type(a["result"]) in (int, float) and math.isclose(a["result"], 2*.8*.6/(.8+.6),
                rel_tol=1e-6, abs_tol=1e-6) for a in calculated), "correct calculator value")
    require(any(s["source_type"] == "curated_note" and
                s["citation_id"].startswith("KB:classification_metrics-") and
                "[" + s["citation_id"] + "]" in data["answer"] for s in data["sources"]),
            "actual local formula citation")
    print("Run ID:", data["run_id"])
    print("Answer:", data["answer"])
    print("Actions:", [(a["tool_name"],a["step"],a["status"]) for a in actions])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use configured Gemini (API calls); one development query.")
    args = parser.parse_args()
    if args.live:
        print("LIVE MODE: real model and local tools; not a benchmark rerun.", flush=True)
        with TestClient(create_app(), base_url="http://127.0.0.1") as client:
            response = client.post("/api/v1/ask",json={"query":DEPENDENT_QUERY})
            require(response.status_code == 200, "HTTP response received")
            data = response.json()
            print("Terminal status:", data["status"], "Error:", data["error"], flush=True)
            check_dependent(data)
        return

    print("OFFLINE MODE: Stage 12 scripted model, real local calculator/retriever, no external APIs.", flush=True)
    from scripts.stage12_manual_checks import DevelopmentModel, verify, web_search
    from src.agent.runner import run_agent
    from src.config import get_settings
    from src.tools.calculator import calculator
    from src.tools.retriever import retrieve_documents
    settings = get_settings()
    directory = Path(settings.logs_dir) / "traces"
    observed = []
    def execute(request):
        scenario = "error" if request.query == "Evaluate 1 / 0 and explain the outcome." else "dependent"
        result = run_agent(request, settings=settings, model=DevelopmentModel(scenario),
                           tools={"calculator":calculator, "retrieve_documents":retrieve_documents,
                                  "web_search":web_search}, trace_dir=directory)
        observed.append((scenario, result))
        return result, configured_secrets(settings)

    with TestClient(create_app(execute), base_url="http://127.0.0.1") as client:
        require(client.get("/health").status_code == 200, "health endpoint")
        require(client.get("/api/v1/evaluation").status_code == 200, "final evaluation available")
        require(client.post("/api/v1/ask",json={"query":""}).status_code == 422, "invalid request rejected")
        response = client.post("/api/v1/ask",json={"query":DEPENDENT_QUERY})
        require(response.status_code == 200, "dependent HTTP response")
        check_dependent(response.json())
        response = client.post("/api/v1/ask",json={"query":"Evaluate 1 / 0 and explain the outcome."})
        require(response.status_code == 200, "tool error HTTP response")
        data = response.json()
        require(data["status"]=="partial" and data["error"]["code"]=="TOOL_ISSUES"
                and any(a["tool_name"]=="calculator" and a["status"]=="error" for a in data["actions"]),
                "structured partial response for division by zero")
    require(len(observed)==2, "exactly two scripted agent runs")
    for scenario, result in observed:
        expected = "partial" if scenario=="error" else "completed"
        checks = verify(scenario, result, expected, directory/(result.run_id+".jsonl"))
        for key, passed in checks.items():
            require(passed, f"{scenario}: {key}")
    print("STAGE 18 OFFLINE HTTP ACCEPTANCE PASSED")


if __name__ == "__main__":
    main()
