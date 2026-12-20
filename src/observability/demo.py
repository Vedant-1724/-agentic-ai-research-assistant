"""Offline demonstration of tracing with a scripted model and real calculator.

The retrieval result is a labelled fixture. No LLM API, Tavily or vector DB
is contacted. The script reads the returned passage before choosing arithmetic.
"""
import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.agent.runner import run_agent
from src.agent.schemas import AgentInput
from src.tools.calculator import calculator


QUERY = "Estimate the raw storage in MiB for 4096 float32 vectors using the project embedding model."
NOTE_ID = "KB:embeddings-demo-fixture"


@tool
def retrieve_documents(query: str, top_k: int = 3) -> dict:
    """Return a controlled local-note fixture for the offline demonstration."""
    return {"status": "success", "result_count": 1, "results": [{
        "citation_id": NOTE_ID, "title": "Embeddings (demo fixture)",
        "source_type": "curated_note", "source_url_role": "further_reading",
        "source_url": "https://www.sbert.net/", "document_id": "embeddings",
        "chunk_id": "embeddings-demo-fixture",
        "content": "The model outputs 384 values per embedding. Float32 uses four bytes per value."
    }]}


def call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args,
                                             "id": call_id, "type": "tool_call"}])


class DemoModel:
    """A deterministic test double that checks the preceding tool result."""

    def bind_tools(self, tools):
        if {t.name for t in tools} != {"retrieve_documents", "calculator"}:
            raise ValueError("Unexpected demo tool registry.")
        return self

    def invoke(self, messages):
        last = messages[-1]
        if not isinstance(last, ToolMessage):
            return call("retrieve_documents", {"query": "embedding dimensions and float32 storage"},
                        "demo-retrieval")
        payload = json.loads(last.content)
        if last.tool_call_id == "demo-retrieval":
            text = payload["evidence"][0]["content"]
            dims = int(re.search(r"(\d+) values per embedding", text).group(1))
            width = {"four": 4}[re.search(r"uses (\w+) bytes per value", text).group(1)]
            return call("calculator", {"expression": f"4096*{dims}*{width}/1048576"},
                        "demo-calculation")
        value = payload["output"]["result"]
        return AIMessage(content=f"Raw storage is {value:g} MiB before overhead. [{NOTE_ID}]")


def run_demo(directory):
    settings = SimpleNamespace(gemini_model="scripted-demo-model",
                               max_agent_steps=5, max_tool_calls=4)
    return run_agent(AgentInput(query=QUERY, prompt_variant="customised"),
                     settings=settings, model=DemoModel(),
                     tools={"retrieve_documents": retrieve_documents, "calculator": calculator},
                     trace_dir=directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=Path("artifacts/logs/traces"))
    args = parser.parse_args()
    response = run_demo(args.trace_dir)
    path = args.trace_dir / f"{response.run_id}.jsonl"
    if response.status != "completed" or not path.is_file():
        raise SystemExit("Offline trace demo failed.")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    tools = [r for r in rows if r["event"] == "tool_finished"]
    expected = ["retrieve_documents", "calculator"]
    if ([r["tool_name"] for r in tools] != expected or
            any(r["status"] != "success" for r in tools) or
            tools[0]["step"] >= tools[1]["step"] or tools[1]["output"]["result"] != 6 or
            not response.citations or rows[-1]["event"] != "run_finished"):
        raise SystemExit("Unexpected offline trace or output.")
    print("OFFLINE DEMO (scripted model, retrieval fixture, real calculator)")
    for row in tools:
        print(f"Step {row['step']} | {row['tool_name']} | {row['purpose']}")
        print("  Inputs:", row["arguments"])
        print("  Outcome:", row["output"])
    print("Answer:", response.answer)
    print("Trace:", path)
    print("Stage 11 offline demonstration: PASSED")


if __name__ == "__main__":
    main()
