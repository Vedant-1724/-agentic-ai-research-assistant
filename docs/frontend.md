# TechMentor — Streamlit research workspace

The UI is a separate local HTTP client for the Stage 18 FastAPI service. It uses
the shared Pydantic public response contracts without importing the model
provider, agent graph, vector store or API credentials. Install in a separate
environment to preserve all backend and frozen evaluation dependencies.

## Windows setup (repository root)

```powershell
# With the original backend environment active:
python -m venv .venv/frontend-env
$uiPython = Join-Path (Get-Location).Path ".venv/frontend-env/Scripts/python.exe"
& $uiPython -m pip install -r requirements-ui.txt
& $uiPython -m pip check
& $uiPython -m frontend.ui_smoke
```

Use the already ignored .venv directory for the separate environment. Keep
requirements-lock.txt and requirements-api-lock.txt unchanged. Save the actual
frontend environment versions with:

```powershell
& $uiPython -m pip freeze | Set-Content -Encoding ascii requirements-ui-lock.txt
```

## Run both services (two terminals, same project root)

Terminal 1 (original backend venv; requires configured ignored .env and local index):

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Terminal 2 (frontend venv, no provider secrets required):

```powershell
& ".\.venv\frontend-env\Scripts\python.exe" -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://127.0.0.1:8501 manually. Stop each server with Ctrl+C. Do not expose
either port publicly. Streamlit config uses a light theme and disables its usage
analytics. Backend liveness does not certify model availability or quota.

## Use

- Choose the customised TechMentor or baseline strategy.
- Enter a question or use a development example, and click Run agent once.
- Inspect terminal status, answer, actual citations, observable ordered tool
  actions (purpose, redacted arguments, result/count and timing), model steps,
  token usage and run ID. The run ID relates to the original private trace.
- Select Evaluation to view actual final aggregates read from the backend,
  including provider failures. The tab never triggers an evaluation or model call.
- Questions are independent runs. Streamlit reruns do not resubmit an old
  question. A failed new HTTP request clears the previous displayed result.
  The UI does not expose private JSONL files or internal model reasoning.

The evaluation compares 30 cases per variant using AI-assisted rubric review,
real model runs and frozen web fixtures. The baseline experienced provider
rate limits, and pacing differed, so the observed difference is not proof
that the personalised prompt alone caused the effect.

## Verification

Run backend-venv tests from the root:

```powershell
python -m pytest tests/test_frontend_client.py -q --tb=short
python -m pytest -m "not live" -q --tb=short
```

The 14 client tests use a temporary loopback HTTP server, no external APIs. The
UI AppTest uses injected public-response fixtures to check initial render,
evaluation scores, successful answer/action/source state, rerun protection and
transport error rendering; it does not count toward benchmark cases.

For manual live demonstration, use the F1 example once. This invokes the
configured Gemini API and actual tools. Expected arithmetic is about 0.685714,
with knowledge retrieval followed by the calculator. If provider availability
prevents completion, capture the structured error; do not continuously retry.
The existing evaluation and Stage 18 local-tool integration remain valid.

## Limitations

Local single-user UI, not an authenticated web service. The client accepts only
a fixed loopback backend; redirects and environment proxies are disabled.
The read timeout is not a cancellation mechanism: FastAPI may still be
executing after timeout, so do not immediately resubmit. The original backend
retains its one-run lock and configured tool/model budgets. Untrusted answer
HTML and bracket link/image syntax are escaped; source links are separately
validated HTTP(S) URLs. Redaction is best-effort, not a guarantee of anonymity.
Do not submit sensitive information. The latest answer is kept in browser
session state only; private traces follow the backend's existing local policy.
