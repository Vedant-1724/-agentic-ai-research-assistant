"""Private case checkpoints, rubric review and denominator-safe summaries."""
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from uuid import uuid4

from src.evaluation.dataset import canonical_sha256


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
                             encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_checkpoints(directory, benchmark):
    directory = Path(directory)
    known = {c.case_id for c in benchmark.cases}
    result = {}
    for path in sorted((directory / "cases").glob("*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        if path.stem != item.get("case_id") or path.stem not in known:
            raise ValueError("Unexpected evaluation checkpoint.")
        result[path.stem] = item
    return result


def create_review(rows, previous=None):
    previous = previous or {}
    reviews = {}
    for case_id, row in rows.items():
        if not row["score"]["mechanical_pass"]:
            continue
        fingerprint = canonical_sha256(row)
        old = previous.get(case_id)
        if old and old.get("case_sha256") == fingerprint:
            reviews[case_id] = old
        else:
            reviews[case_id] = {"case_sha256": fingerprint, "decision": "pending", "notes": ""}
    return reviews


def review_decision(row, review):
    if not row["score"]["mechanical_pass"]:
        return "failed"
    if review is None:
        return "pending_review"
    if review.get("case_sha256") != canonical_sha256(row):
        raise ValueError("Review refers to different case evidence.")
    decision = review.get("decision")
    notes = review.get("notes")
    if decision not in {"pending", "pass", "fail"} or not isinstance(notes, str):
        raise ValueError("Invalid review decision.")
    if decision == "pending":
        return "pending_review"
    if not notes.strip():
        raise ValueError("Review pass or fail requires a short justification.")
    return "passed" if decision == "pass" else "failed"


def summarize(benchmark, rows, reviews):
    eligible = {c.case_id for c in benchmark.cases}
    if not set(rows) <= eligible or not set(reviews) <= set(rows):
        raise ValueError("Unexpected result or review ID.")
    states = {}
    for case in benchmark.cases:
        row = rows.get(case.case_id)
        states[case.case_id] = (review_decision(row, reviews.get(case.case_id)) if row else "not_run")
    total = len(benchmark.cases)
    counts = Counter(states.values())
    category = {}
    for case in benchmark.cases:
        item = category.setdefault(case.category, {"planned": 0, "passed": 0, "pending_review": 0,
                                                  "failed": 0, "not_run": 0})
        item["planned"] += 1
        item[states[case.case_id]] += 1
    for item in category.values():
        item["pass_rate_percent"] = round(100 * item["passed"] / item["planned"], 2)
    numeric = [c for c in benchmark.cases if c.expected.numeric]
    citation_cases = [c for c in benchmark.cases if c.expected.document_ids or c.expected.source_urls]
    def has_checks(case, *keys):
        checks = rows.get(case.case_id, {}).get("score", {}).get("checks", {})
        return all(checks.get(k) is True for k in keys)
    def rate(cases, predicate):
        count = sum(predicate(c) for c in cases)
        return {"passed": count, "planned": len(cases),
                "percent": round(100 * count / len(cases), 2) if cases else None}
    latency = sorted(r["elapsed_seconds"] for r in rows.values())
    failures = Counter(reason for row in rows.values() for reason in row["score"]["failure_reasons"])
    for case_id, review in reviews.items():
        if review_decision(rows[case_id], review) == "failed" and rows[case_id]["score"]["mechanical_pass"]:
            failures["rubric_review_failed"] += 1
    diagnostics = Counter(str(r["score"].get("provider_diagnostic", {}).get("http_status"))
                          for r in rows.values() if isinstance(r["score"].get("provider_diagnostic"), dict)
                          and r["score"]["provider_diagnostic"].get("http_status") is not None)
    return {
        "planned": total, "attempted": len(rows), "passed": counts["passed"], "failed": counts["failed"],
        "pending_review": counts["pending_review"], "not_run": counts["not_run"],
        "mechanical_pass": sum(r["score"]["mechanical_pass"] for r in rows.values()),
        "model_failure_count": sum(r["score"]["model_failure"] for r in rows.values()),
        "pass_rate_percent": round(100 * counts["passed"] / total, 2),
        "final": len(rows) == total and counts["pending_review"] == 0,
        "category": category,
        "tool_compliance": rate(benchmark.cases, lambda c: has_checks(c, "tool_order", "tool_policy")),
        "numeric_accuracy": rate(numeric, lambda c: has_checks(c, "calculator_value", "answer_value")),
        "citation_compliance": rate(citation_cases, lambda c: has_checks(c, "citation_provenance")),
        "reviewed_evidence_case_success": rate(citation_cases, lambda c: states[c.case_id] == "passed"),
        "trace_integrity": rate(benchmark.cases, lambda c: has_checks(c, "trace_integrity")),
        "mean_seconds": round(mean(latency), 3) if latency else None,
        "p95_seconds": latency[math.ceil(len(latency)*.95)-1] if latency else None,
        "reported_total_tokens": sum(r.get("token_usage", {}).get("total_tokens", 0) for r in rows.values()),
        "usage_unknown_cases": sum(r.get("usage_complete") is not True for r in rows.values()),
        "failure_reasons": dict(failures), "upstream_http_statuses": dict(diagnostics),
        "case_states": states,
    }
