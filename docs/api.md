# TechMentor FastAPI backend

The HTTP adapter calls the existing LangGraph runner without changing the
agent, prompts, corpus, scoring or evaluation fixtures. The HTTP default is
the customised TechMentor persona; direct Python and evaluation defaults
are unchanged. This is a **local application**, not a production public API.

## Start (PowerShell, from the repository root)

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -c requirements-lock.txt -r requirements-api.txt
python -m pip check
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Open http://127.0.0.1:8000/docs for Swagger UI.

Use the pre-existing evaluated environment and configured ignored .env.
Keep requirements-lock.txt unchanged: its hash is part of the frozen evaluation
manifest. The optional API requirements are separate. Record the API-extended
environment in requirements-api-lock.txt after validation. Install with existing
versions constrained; do not blindly upgrade the evaluated runtime.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Process liveness (no model, index, or external connectivity check) |
| GET | /api/v1/evaluation | Final baseline/customised aggregate results only |
| POST | /api/v1/ask | Execute one bounded agent run |

```powershell
$body = @{
    query = "Calculate 17 * 23."
    prompt_variant = "customised"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/ask" `
    -Method Post -ContentType "application/json" -Body $body -TimeoutSec 600
```

Request fields: query (nonempty, max 8000 characters), optional prompt_variant
("customised", the API default, or "baseline"). Additional fields are rejected.

The response includes run_id, model_id, prompt_variant, terminal status, answer,
sources (selected citation IDs, titles, types and URL roles), actions (tool name,
step, diagnostic status, purpose, allowlisted input and numeric result/count),
execution budget, provider-reported token usage, safe error and elapsed seconds.
No raw tool outputs, citation excerpts, model message history, private file
paths or provider exceptions are exposed. Configured secrets and recognised
credential patterns are redacted from display text. URLs containing detected
secrets are omitted. This is best-effort redaction, not a guarantee that all
personal information is removed.

HTTP 200 means a validated terminal agent response, not necessarily successful
task completion: inspect status ("completed", "partial", "failed" or
"budget_exhausted") and error. HTTP 422 indicates invalid input; 503 indicates
busy agent or unavailable evaluation reports; 500 indicates unexpected internal
failure. Never automatically retry an expensive agent request. The single-run
lock rejects overlapping requests in the same process; liveness stays available.
The lock is process-local, so run exactly one worker. The provider timeout is not
an overall request deadline and a disconnected client may not cancel a run.
Private per-run JSONL logs remain in artifacts/logs/traces/ via the original
runner. Inputs are recorded according to the existing private tracing policy.
Do not submit sensitive data. No authentication, distributed rate limiting,
public deployment or production concurrency guarantees are provided. Keep the
service loopback-bound; no cross-origin browser API is enabled.

The evaluation endpoint reads public final reports; it never reruns evaluation.
The displayed 70% and 90% rates use AI-assisted rubric review on real Gemini
runs with frozen synthetic web fixtures, and are not a causal estimate of
prompt improvement. See docs/evaluation_report.md for the full limitations.

## Tests and verification

```powershell
python -m pytest tests/test_api.py -q --tb=short
python -m scripts.stage18_api_acceptance
python -m pytest -m "not live" -q --tb=short
```

Unit tests inject validated terminal responses. The offline integration smoke
runs a scripted model through the actual graph and local calculator/retriever
and checks the actual private traces; it does not measure model performance.
Optional real-provider probe (uses Gemini quota and may fail due to service
availability; not part of the frozen benchmark):

```powershell
python -u -m scripts.stage18_api_acceptance --live
```
