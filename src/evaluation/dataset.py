"""Versioned, provider-independent benchmark definitions and validation."""
import argparse
import ast
import hashlib
import json
import math
import operator
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK = ROOT / "data/benchmarks/agent_benchmark_v1.json"
FIXTURES = ROOT / "data/fixtures/web_fixtures_v1.json"
CORPUS = ROOT / "data/documents/technical_corpus.json"
COUNTS = {"rag": 5, "calculator": 5, "web": 5, "multi_step": 10, "robustness": 5}
ToolName = Literal["calculator", "retrieve_documents", "web_search"]
Category = Literal["rag", "calculator", "web", "multi_step", "robustness"]
TerminalStatus = Literal["completed", "partial", "failed", "budget_exhausted"]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class ToolCheck(Schema):
    name: ToolName
    status: Literal["success", "error"] = "success"
    result_count: Annotated[int, Field(ge=0, le=20)] | None = None

    @model_validator(mode="after")
    def count_applies(self):
        if self.result_count is not None and (self.name == "calculator" or self.status != "success"):
            raise ValueError("Result count applies only to successful searches.")
        return self


class NumericTarget(Schema):
    value: float
    unit: Text
    gold_expression: Text
    abs_tolerance: Annotated[float, Field(gt=0)] = 1e-6
    rel_tolerance: Annotated[float, Field(ge=0)] = 1e-6


class Expected(Schema):
    statuses: Annotated[list[TerminalStatus], Field(min_length=1)]
    error_codes: list[Text] = Field(default_factory=list)
    # Requirements in a stage may be satisfied in the same model step;
    # successive stages require strictly increasing model steps.
    tool_stages: Annotated[list[Annotated[list[ToolCheck], Field(min_length=1)]], Field(min_length=1)]
    forbidden_tools: list[ToolName] = Field(default_factory=list)
    document_ids: list[Text] = Field(default_factory=list)
    source_urls: list[Text] = Field(default_factory=list)
    numeric: NumericTarget | None = None
    # Each group requires any listed phrase (case-insensitive). These are
    # screening checks. The rubric is the authoritative qualitative criterion.
    answer_groups: list[Annotated[list[Text], Field(min_length=1)]] = Field(default_factory=list)
    forbidden_answer_terms: list[Text] = Field(default_factory=list)
    rubric: Annotated[list[Text], Field(min_length=1)]

    @model_validator(mode="after")
    def coherence(self):
        requirements = [t for stage in self.tool_stages for t in stage]
        names = {t.name for t in requirements}
        if names.intersection(self.forbidden_tools):
            raise ValueError("A required tool is forbidden.")
        if any(len({t.name for t in stage}) != len(stage) for stage in self.tool_stages):
            raise ValueError("Duplicate tools inside a stage.")
        if self.document_ids and "retrieve_documents" not in names:
            raise ValueError("Local citation requirement needs retrieval.")
        if self.source_urls and "web_search" not in names:
            raise ValueError("Web citation requirement needs search.")
        if self.numeric and not any(t.name == "calculator" and t.status == "success" for t in requirements):
            raise ValueError("Numeric targets require successful calculator execution.")
        if any(s != "completed" for s in self.statuses) and not self.error_codes:
            raise ValueError("Non-completed outcomes need allowed error codes.")
        return self


class EvaluationCase(Schema):
    case_id: Annotated[str, StringConstraints(pattern=r"^(R|C|W|M|X)\d{2}$")]
    category: Category
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
    expected: Expected


class Benchmark(Schema):
    schema_version: Literal[1]
    benchmark_id: Literal["techmentor-benchmark-v1"]
    corpus_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    fixture_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    cases: Annotated[list[EvaluationCase], Field(min_length=30, max_length=30)]

    @model_validator(mode="after")
    def inventory(self):
        if Counter(c.category for c in self.cases) != COUNTS:
            raise ValueError("Unexpected benchmark category counts.")
        for values in ([c.case_id for c in self.cases],
                       [" ".join(c.query.casefold().split()) for c in self.cases]):
            if len(set(values)) != len(values):
                raise ValueError("Duplicate benchmark case ID or query.")
        prefixes = {"rag": "R", "calculator": "C", "web": "W", "multi_step": "M", "robustness": "X"}
        for case in self.cases:
            if not case.case_id.startswith(prefixes[case.category]):
                raise ValueError("Case ID and category disagree.")
            if case.category == "multi_step":
                names = {t.name for stage in case.expected.tool_stages for t in stage}
                if len(names) < 2 or len(case.expected.tool_stages) < 2:
                    raise ValueError("Multi-step cases must require distinct tools in successive steps.")
        return self


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def canonical_sha256(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def calculate_gold(expression):
    """Validate committed gold arithmetic without eval or model/tool execution."""
    if len(expression) > 200:
        raise ValueError("Gold expression too long.")
    expression_ast = ast.parse(expression, mode="eval")
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.Pow: operator.pow}

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = visit(node.operand)
            value = -value if isinstance(node.op, ast.USub) else value
        elif isinstance(node, ast.BinOp) and type(node.op) in binary:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 20:
                raise ValueError("Gold exponent too large.")
            value = binary[type(node.op)](left, right)
        else:
            raise ValueError("Unsupported gold expression.")
        if not math.isfinite(value) or abs(value) > 1e20:
            raise ValueError("Invalid gold value.")
        return value

    return float(visit(expression_ast.body))


def load_benchmark(benchmark_path=BENCHMARK, fixture_path=FIXTURES, corpus_path=CORPUS):
    from src.evaluation.fixtures import load_fixtures, search_fixture
    raw = read_json(benchmark_path)
    dataset = Benchmark.model_validate(raw)
    catalog = load_fixtures(fixture_path)
    corpus = read_json(corpus_path)
    if canonical_sha256(corpus) != dataset.corpus_sha256:
        raise ValueError("Benchmark corpus fingerprint mismatch.")
    if canonical_sha256(read_json(fixture_path)) != dataset.fixture_sha256:
        raise ValueError("Benchmark fixture fingerprint mismatch.")
    docs = {d["document_id"] for d in corpus["documents"]}
    for case in dataset.cases:
        expected = case.expected
        if not set(expected.document_ids) <= docs:
            raise ValueError(f"Unknown expected document in {case.case_id}.")
        uses_web = any(t.name == "web_search" for stage in expected.tool_stages for t in stage)
        fixture_result = search_fixture(case.query, catalog=catalog) if uses_web else {"status": "success", "results": []}
        if fixture_result["status"] != "success":
            raise ValueError(f"Invalid fixture query in {case.case_id}.")
        if not set(expected.source_urls) <= {r["url"] for r in fixture_result["results"]}:
            raise ValueError(f"Expected source absent from fixture query in {case.case_id}.")
        for stage in expected.tool_stages:
            for tool in stage:
                if tool.name == "web_search" and tool.result_count is not None:
                    if fixture_result["result_count"] != tool.result_count:
                        raise ValueError(f"Unexpected web result count for {case.case_id}.")
        if expected.numeric:
            target = expected.numeric
            if not math.isclose(calculate_gold(target.gold_expression), target.value,
                                rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"Gold calculation mismatch in {case.case_id}.")
    return dataset


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    benchmark = load_benchmark()
    print("Benchmark:", benchmark.benchmark_id)
    for category, count in COUNTS.items():
        print(f"  {category}: {count}")
    print("Total cases:", len(benchmark.cases))
    print("Numeric targets:", sum(c.expected.numeric is not None for c in benchmark.cases))
    print("Benchmark SHA-256:", canonical_sha256(read_json(BENCHMARK)))
    print("Fixture SHA-256:", benchmark.fixture_sha256)
    print("Corpus SHA-256:", benchmark.corpus_sha256)
    print("Dataset, references and gold calculations: PASSED")
    print("No agent or external API was called. Evaluation pass rate remains unmeasured.")


if __name__ == "__main__":
    main()
