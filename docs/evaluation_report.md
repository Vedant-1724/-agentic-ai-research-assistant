# TechMentor evaluation report — frozen benchmark v1

**Final reviewed result: baseline 21/30 (70%); customised 27/30 (90%).**  
Review date: 2026-12-20. All 60 planned model executions were completed, including
failures. The denominator is 30 for each variant. The 48 mechanically eligible
responses were individually assessed by an AI assistant against the frozen
rubrics, stored answers and tool outputs. This is AI-assisted qualitative
review, not an independent human assessment. No mechanically failed case was
promoted. The original checkpoints and failure outcomes are unchanged.

## Method

- Frozen 30-case benchmark: 5 RAG, 5 calculator, 5 web, 10 dependent multi-step,
  5 robustness. Expected outcomes and gold calculations were set before runs.
- Real Gemini `gemini-3.5-flash-lite`, actual local calculator and Chroma retriever,
  deterministic synthetic web fixtures (not live internet retrieval).
- Baseline prompt: `baseline-v1`; specialised persona: `techmentor-v1`.
  Both saved manifests match in every field except prompt identity, including
  tool/runtime configuration, source hashes, benchmark, corpus and fixtures.
- Per-case scoring was recomputed against all 60 saved response records.
  All 48 eligible checkpoint hashes matched the original review entries.
  The stored trace-integrity verdict was reused; raw trace JSONL was not
  independently inspected in this review. Actual trace inspection is performed
  by the evaluation harness during execution.
- The fixed mechanical rules check tool choice/order, terminal outcome,
  numeric answers and actual calculator outputs, citations and trace fidelity.
  The additional qualitative review checks rubric claims against tool evidence.
  A final pass requires both. Expected partial/empty responses may pass if
  the rubric explicitly calls for graceful handling.

## Results

| Metric | Baseline | Customised |
|---|---:|---:|
| Final passes | 21/30 (70%) | 27/30 (90%) |
| Failures | 9 | 3 |
| Pending review / not run | 0 / 0 | 0 / 0 |
| RAG | 1/5 | 3/5 |
| Calculator | 3/5 | 5/5 |
| Web fixtures | 5/5 | 5/5 |
| Dependent multi-step | 7/10 | 9/10 |
| Robustness | 5/5 | 5/5 |
| Tool compliance | 28/30 (93.33%) | 30/30 (100%) |
| Numeric accuracy | 11/15 (73.33%) | 15/15 (100%) |
| Citation compliance | 15/22 (68.18%) | 19/22 (86.36%) |
| Reviewed evidence-case success | 15/22 (68.18%) | 19/22 (86.36%) |
| Recorded trace integrity | 30/30 | 30/30 |
| HTTP 429 provider failures | 4 | 0 |
| Mean case seconds | 9.229 | 11.858 |
| P95 case seconds | 37.449 | 35.128 |
| Reported total tokens | 69,927 | 119,891 |
| Cases with incomplete token usage | 4 | 0 |

The observed improvement is 6 more passes / 30 (+20 percentage points).
On the matched diagnostic subset with the four baseline rate-limited IDs
excluded from **both** arms (C03/C04/M07/M08), baseline scored 21/26 (80.77%)
and customised scored 24/26 (92.31%), a difference of 11.54 percentage points.
This is a secondary diagnostic, not a replacement for the complete benchmark.
Baseline initially ran bursts; customised used paced batches from the start.
Provider availability and pacing confound the comparison. These are single-run
observations, not proof that the prompt alone caused the improvement.
Timing excludes cooldowns and includes variable cold starts. Incomplete
baseline token accounting prevents a fair token-cost comparison.

## Failure analysis

| Case | Baseline | Customised |
|---|---|---|
| R01 | Empty retrieval, missing citation | Pass; reformulated broader query |
| R02 | Empty retrieval, missing citation | Pass; relevant leakage note retrieved |
| R03 | Empty retrieval, missing causal-mask citation | Same failure |
| R05 | Empty retrieval, missing drift citation | Same failure |
| C03 | 429 after correct calculation | Pass |
| C04 | 429 after correct calculation | Pass |
| M07 | 429 after search | Pass |
| M08 | 429 before tools | Partial: invalid citation despite correct 80 tokens/s |
| M10 | Partial: invalid citation despite correct 12,750 files | Pass |

Retrieval misses do not prove the topic is absent from the corpus. R03 and R05
show persistent evidence-discovery limitations. Citation markers can be
malformed even when the underlying tool evidence and arithmetic are correct.
Baseline W02 and customised M03 each had a wrapped duplicate citation marker
but included an exact valid marker to the same supporting evidence; the rubric
and fixed mechanical checks were satisfied. Do not infer that every inline
marker is flawless from the citation-compliance metric.

## Recommendations and reproduction

Prefer the customised prompt for the application, given the observed results.
Keep rate-limit pacing, improve retrieval via query rewriting or hybrid
lexical/dense search on a separate development set, and strengthen citation
format validation. Do not tune the frozen benchmark or replace failed cases
and present the resulting score as the original experiment. Repeat both
variants at identical pacing for a stronger comparison. The five synthetic web
cases cannot establish real-world search accuracy.

The full 30-case expected outcomes are in
`data/benchmarks/agent_benchmark_v1.json`. Aggregated metadata and scores are
in `artifacts/evaluation_results/baseline_summary.json` and
`artifacts/evaluation_results/customised_summary.json`; the
`case_comparison.csv` includes every case, review/failure notes and checkpoint
hashes. Raw checkpoints and traces remain private under ignored logs.
The original runs can be reviewed offline with
`python -m src.evaluation.runner --review --run-dir artifacts/logs/evaluation/baseline-v1`
and the analogous customised-v1 path. Fresh live runs require the configured
Gemini API, rebuilt local index and fixture data; their results may differ.
