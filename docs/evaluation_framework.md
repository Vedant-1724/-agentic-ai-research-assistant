# Stage 14 | Evaluation framework

The Stage 13 benchmark and all production agent interfaces are unchanged.
The evaluation harness uses the actual configured model for scored runs,
real local retrieval and calculator tools, and a deterministic synthetic
web catalog. The tool registry is identical for both prompt variants.

## Offline verification

```powershell
python -m pytest tests/test_evaluation_framework.py -q --tb=short
python -m src.evaluation.runner --smoke
```

The smoke test uses a scripted model, real calculator, temporary trace and
a development-only question. It proves that the harness can read the actual
agent response and trace. This is not a scored benchmark.

## Scoring

Only the question and prompt variant are passed to the agent. The evaluator
holds the expected outcomes separately. It compares the selected prompt/model,
terminal status and allowed error codes, required calls in strict inter-stage
order, tool policy, result counts, actual citation IDs and inline citations,
numerical calculator output and labelled final result (with units), prohibited
terms, and the persisted trace against the response. A tool call with the
wrong status or wrong result cannot satisfy the relevant check.

The phrase groups are advisory screens because a keyword match cannot prove
correct factual association or entailment. Every mechanical-pass case must
be reviewed against its exact qualitative rubric and actual tool evidence.
This includes checking numerical argument meaning and evidence dependence,
rather than treating the correct number alone as proof of a valid calculation.
Mechanical failures remain failures. A reviewer may reject a mechanically
passing case but cannot promote a failed mechanical check.

For both variants, pass rate uses all 30 planned cases as denominator.
Pending reviews, model failures, unexpected local exceptions and unrun cases
never count as passes. The provisional reviewed-pass fraction is a lower bound
until the run is complete and all eligible reviews are resolved. The summary
also reports per-category scores, tool compliance, numeric accuracy, citation
compliance, reviewed evidence-case success, latency mean/p95, trace integrity,
observed token totals, usage completeness and failure counts. Citation
compliance is a provenance metric; it does not alone establish grounding.

## Live run commands (deferred until Stage 9B/12B acceptance)

Do not run these during offline Stage 14.

```powershell
python -m src.evaluation.runner --live --variant baseline --run-dir artifacts/logs/evaluation/baseline-v1
python -m src.evaluation.runner --live --variant customised --run-dir artifacts/logs/evaluation/customised-v1
```

The initial manifest binds the exact model, prompt hash, corpus, benchmark,
fixtures, budgets, relevant source hashes and requirements lock. Every case
writes a private checkpoint immediately. If two consecutive model failures
occur, or a local execution exception occurs, the runner pauses and preserves
the actual failures. Exit code 2 denotes an incomplete run. A paused run can
be resumed with the same configuration:

```powershell
python -m src.evaluation.runner --live --variant baseline --run-dir artifacts/logs/evaluation/baseline-v1 --resume
```

A small preliminary batch can use `--max-cases 2`. It is incomplete and not
a final score. Use --resume to run remaining cases. Existing attempted cases
are retained, including failures. A changed model or prompt requires a new
run directory and matched comparison. The tool fixture is not real web
research; separate Tavily live tests verify provider connectivity.

## Review and report

Each run has manifest.json, cases/<case-id>.json, traces/<run-id>.jsonl,
review.json and summary.json. Case checkpoints include the question, expected
rubric, actual answer, selected evidence, actual tool records, screening checks,
timing and token information. Treat case reports and traces as private.
Best-effort credential redaction reduces accidental key exposure but does not
remove all private data. Do not commit the raw logs.

For each candidate in review.json, compare the actual response and tool records
with the expected rubric using the matching private case JSON. Set decision to
"pass" or "fail" and give a short, evidence-based explanation in notes.
A "pending" decision stays unresolved. Keep the case_sha256 unchanged.
Review decisions are bound to the exact checkpoint and cannot override
mechanical failures. An example of a decision for a correct calculation:

```json
{"decision": "pass", "notes": "The requested calculation, result and units agree with the rubric."}
```

After review, refresh the summary:

```powershell
python -m src.evaluation.runner --review --run-dir artifacts/logs/evaluation/baseline-v1
```

Only publish the reviewed summary and deliberately sanitised examples after
checking the contents. The benchmark pass rate is unmeasured until real live
cases have been run and reviewed.
