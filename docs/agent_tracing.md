# Stage 11 | Agent tracing

TechMentor creates a separate JSON Lines file for each run under
`artifacts/logs/traces/<run_id>.jsonl` using the configured logs directory.
Each line is an independent JSON object with schema version 1, run ID, sequence,
UTC timestamp and elapsed time. Generated logs remain Git-ignored.

## Event types

| Event | Information recorded |
|---|---|
| run_started | Configured model ID, configured or injected model/tools, prompt version and SHA-256, budgets |
| model_started | Model step number |
| model_finished | Step, elapsed time, available token counts, safe upstream error category and status |
| tool_started | Call ID, tool name, step, sanitised arguments and observable action purpose |
| tool_finished | Call ID, tool status, duration, numerical result or evidence IDs and result count |
| tool_rejected | Rejected call, permitted arguments and preflight reason |
| tool_batch_rejected | Step and budget or protocol rejection category |
| model_binding_failed | Safe error classification for unsuccessful model initialisation |
| run_finished | Terminal agent status, budgets, totals, usage completeness, citations and error code |
| run_aborted | Safe error classification for an unexpected exception propagated to the caller |

The tool purpose comes from the existing tool registry. It describes what
the action accomplishes. The trace does not reconstruct hidden model reasoning.
If a budget prevents execution, the trace does not claim any tool ran.

A missing usage record is `null`. The terminal response retains its existing
aggregate usage contract, which can contain zero for unreported usage.
The trace separately counts model steps with reported and unknown usage.
SDK retries inside a single logical model call are not individually counted.
Error classification is best effort using known numeric status codes in the
exception chain and built-in timeout errors. Potential retryability is a
diagnostic hint; no retry behaviour or terminal agent status is changed.

The logger deliberately excludes the original query, complete system prompt,
model response text, raw provider errors, retrieval excerpts, web URLs and
unknown argument fields. It replaces configured Google, Gemini, Tavily,
LangSmith and LangChain API key values and common credential patterns in text.
Free-text tool queries and calculator expressions may still contain personal
or sensitive information. Redaction is best effort. Treat traces as private.
Review any example before sharing it.

Use `run_agent(request, trace_inputs=False)` to omit textual tool arguments.
Use `trace_enabled=False` to disable disk tracing. `trace_dir` overrides the
output directory. Use the default ignored directory for normal project work.
When a trace write fails, the agent continues and emits a warning. An incomplete
trace, missing terminal event, or missing file should be reported as an
observability failure during evaluation. A stopped process may leave a partial
final line. Parse traces as data and check completeness before scoring.

## Offline demo

From the project root and active Python environment, run

```powershell
python -m src.observability.demo
```

The scripted model reads an injected local-note fixture containing the value
384 and the bytes per element. It then calls the real calculator to determine
the memory needed for 4,096 vectors. Expected answer is 6 MiB. The script
prints the actual trace location and verifies retrieval followed by calculation,
with a terminal event. The fixture and model are deterministic test doubles.
This demonstrates trace plumbing and a dependent workflow in development.
Live autonomy and benchmark performance are still unmeasured.

## Regression

```powershell
python -m pytest tests/test_tracer.py tests/test_agent_tracing.py -q --tb=short
python -m pytest -m "not live" -q --tb=short --cov=src --cov-report=term-missing
```
