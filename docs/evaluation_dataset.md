# Stage 13 | Frozen benchmark definition

Benchmark ID is techmentor-benchmark-v1. The 30 new questions cover five
local retrieval tasks, five calculator tasks, five web-fixture tasks,
ten multi-step tasks and five robustness tasks. They are separate from the
Stage 12 development checks and are fixed before any scored model run.

The benchmark file contains the user query, expected agent terminal status,
per-stage required tools and outcomes, forbidden tools, required source IDs,
gold arithmetic with numeric tolerances where applicable, answer phrase groups,
forbidden answer terms and qualitative correctness rubrics.

## Evaluation rules to implement in Stage 14

- Supply only the case query to the agent, with the selected prompt variant.
  Never include the gold result, expected trajectory or rubric in the prompt.
- Match the required tool names and statuses within each required stage.
  A stage can contain multiple tools satisfied in the same or different model
  steps. Every selected call in a subsequent stage must occur strictly after
  all selected calls of the preceding stage. Additional forbidden tool calls
  fail the tool policy check. An invalid/rejected call is not a successful call.
- Check every expected local document ID and synthetic web source URL against
  the actual selected citations. Those citations must originate in tool outputs.
- For numeric cases compare the relevant calculator output and the final
  explicitly labelled Result value (with the requested units) against the
  gold value using the provided tolerances. The unit "unitless" means no
  unit is required. Be tolerant of normal decimal formatting and Markdown.
- Phrase groups are only screening signals. Check every qualitative rubric
  against the answer and cited evidence, including correct association of
  values with entities, negation, conflicting evidence and limitations.
  Record review consistently for both variants. Do not equate a phrase match
  with factual correctness. Preserve failing and unresolved cases.
- Calculate pass rate using all 30 planned cases as denominator per prompt.
  Report tool compliance, numerical accuracy and grounding separately.
  Provider failures, aborted cases and unresolved reviews cannot silently pass.
- Keep the model, budgets, corpus, fixture and scoring rules fixed across the
  baseline and customised runs. Preserve original reports if a later revision
  changes the prompt or dataset.

## Reproducible web fixtures

All external evidence in this benchmark is explicitly fictional. The
`web_fixtures_v1.json` file is a synthetic catalog using reserved .example
hostnames. These sources are controlled test evidence and do not describe
real products, current versions or external websites.

The fixture search matches whole case-insensitive tokens from the actual query
against unique fictional names, ranks matched results by score and caps the
requested result count. It never receives a case ID or the answer key.
Unmatched queries and the intentionally empty fixture produce zero results.
Its limited lookup mechanism evaluates agent tool usage and interpretation
under controlled evidence; it cannot measure real search ranking quality.
Live Tavily is verified separately.

The corpus and fixture hashes bind the benchmark to their exact canonical JSON
content. Changing evidence requires a new benchmark version. JSON serialization
is canonicalized before SHA-256 hashing, so indentation and line endings do not
change the fingerprints.

## Validate locally

```powershell
python -m src.evaluation.dataset
python -m pytest tests/test_evaluation_dataset.py -q --tb=short
```

Validation checks inventory, contract consistency, known corpus document IDs,
fixture responses, fingerprints and independent arithmetic. It does not
execute the agent or produce an evaluation pass rate.
