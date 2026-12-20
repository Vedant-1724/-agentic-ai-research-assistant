# TechMentor — Agentic AI Research & Analysis Assistant

A local research workspace that uses a Gemini-powered LangGraph agent to retrieve technical knowledge, search the web and perform safe calculations. The agent chooses tools and sequences dependent actions, rather than following a fixed question-specific script.

**AI-C2 · Agentic AI Workflow · Task 9 · Valentius Kryptix**  
Developed by Vedant Anil Joshi. Python 3.11 · LangGraph · Google Gemini · ChromaDB · Tavily · FastAPI · Streamlit.

## Results at a glance

| Measured benchmark | Baseline | Customised |
|---|---:|---:|
| Passed / planned | 21/30 | **27/30** |
| Pass rate | 70% | **90%** |
| Knowledge retrieval (RAG) | 1/5 | 3/5 |
| Calculator | 3/5 | 5/5 |
| Controlled web evidence | 5/5 | 5/5 |
| Dependent multi-step | 7/10 | 9/10 |
| Robustness | 5/5 | 5/5 |
| Tool compliance | 28/30 | 30/30 |
| Numeric accuracy | 11/15 | 15/15 |
| Citation compliance | 15/22 | 19/22 |
| Recorded trace integrity | 30/30 | 30/30 |
| Provider rate-limit failures | 4 | 0 |

The **observed difference is +20 percentage points**, not an isolated causal prompt effect. Both runs used the real `gemini-3.5-flash-lite` model, actual local retrieval/calculator, fixed synthetic web fixtures, the same frozen 30-case dataset and AI-assisted rubric review. Baseline initially used bursts; customised used paced batches. The 4 HTTP 429 failures remain failures. All 60 planned attempts are included; no eligible reviews or cases remain unresolved. See the [evaluation report](docs/evaluation_report.md), [case comparison](artifacts/evaluation_results/case_comparison.csv), [baseline summary](artifacts/evaluation_results/baseline_summary.json) and [customised summary](artifacts/evaluation_results/customised_summary.json).

Recorded engineering verification on Windows: **452 offline tests passed, four live tests deselected, 45 subtests passed** on 20 December 2026. Native Gemini integration had previously passed 3/3 with the permanent model pin. The real application also completed a dependent F1 retrieval-and-calculation task. These development checks are not additional benchmark cases.

## Highlights

- An autonomous, bounded research agent with three tools and explicit evidence-dependent execution.
- A versioned specialist prompt that is evaluated against the exact preserved baseline.
- A frozen 30-case benchmark and checkpointed evaluation runner with trace checks, numerical tolerances and rubric-based review.
- A local web interface showing actual citations, ordered tool actions, model-step budgets, elapsed time and the final benchmark comparison.

**Documentation:** [Complete project documentation](docs/PROJECT_DOCUMENTATION.md) brings together architecture, interfaces, benchmark cases and results, tracing, setup, troubleshooting, test history and release verification. The original versioned technical documents and machine-readable results are retained as release-integrity evidence.

## Architecture

```mermaid
flowchart TD
    U[Streamlit research workspace] --> A[FastAPI local service]
    A --> R[Validated request and prompt selection]
    R --> M[LangGraph model node: Gemini]
    M --> D{Tool calls requested?}
    D -->|yes, within budget| T[Validated tool execution]
    T --> K[Curated Chroma knowledge base]
    T --> W[Tavily web search]
    T --> C[Restricted calculator]
    K --> O[Tool results and evidence]
    W --> O
    C --> O
    O --> M
    D -->|no or terminal condition| F[Answer, citations, status, budgets]
    T -.-> L[Private JSONL trace]
    M -.-> L
    F -.-> L
    F --> A
    E[Frozen benchmark + scoring] -.-> R
```

- **Retrieval:** 16 curated technical notes, 30 indexed chunks, pinned all-MiniLM-L6-v2 embeddings (384 dimensions), cosine similarity and bounded retrieval.
- **Web search:** Tavily returns search excerpts; benchmark runs replace this external tool with frozen fictional fixtures.
- **Calculator:** restricted AST-based arithmetic, bounded expression complexity and numeric magnitude; no arbitrary Python evaluation.
- **Orchestration:** structured tool calls/results, evidence provenance, duplicate-call handling and error/budget termination (10 model steps, 15 tool calls).
- **AI-6 customisation:** `baseline-v1` is preserved; `techmentor-v1` adds a specialised technical persona, retrieval/query-refinement rules, dependent calculation instructions, evidence citation and uncertainty handling. This is inference-time prompt customisation, **not model fine-tuning**.
- **Observability:** run-specific JSONL events include tool, arguments, observable purpose, result/count, step, duration and terminal status. They do not expose hidden model reasoning.
- **UI:** independent research runs, prompt selection, ordered actions, sources, budgets, errors and the final evaluation dashboard.

## Quick start — Windows / PowerShell

Use Python 3.11 (tested on 3.11.9). Clone this repository and run commands from its root. The following installation is for a fresh clone; if your existing project is already working, skip dependency installation. The original benchmark lock is intentionally unchanged; the API and UI each have their own captured lock. Installation needs internet access for dependencies and the initial model download. The tested GPU setup used Windows 11, RTX 4050 and PyTorch 2.9.1+cu128.

### 1. Backend environment

```powershell
if (-not (Test-Path .venv\Scripts\python.exe)) { py -3.11 -m venv .venv }
.\.venv\Scripts\Activate.ps1
# Tested CUDA wheel; install only torch from its dedicated index.
python -m pip install --no-deps "torch==2.9.1+cu128" --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-api-lock.txt
python -m pip check
```

For a Windows machine without supported CUDA, use an alternative CPU wheel in a **fresh** environment instead. Do not modify the tracked lock (its fingerprint identifies the benchmark environment):

```powershell
if (-not (Test-Path .venv\Scripts\python.exe)) { py -3.11 -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install --no-deps "torch==2.9.1+cpu" --index-url https://download.pytorch.org/whl/cpu
(Get-Content requirements-api-lock.txt) -replace '^torch==2\.9\.1\+cu128$', 'torch==2.9.1+cpu' |
    Set-Content -Encoding ascii .venv\requirements-cpu.txt
python -m pip install -r .venv\requirements-cpu.txt
python -m pip check
```

The CPU route changes the runtime relative to the original GPU benchmark. Its clean-environment validation is a release check, not an already measured benchmark. Other OS/package combinations are not certified. If a pinned dependency cannot be installed, record the failure; do not silently replace the lock.

### 2. Configure credentials

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

If an existing `.env` is present, edit it rather than overwriting it. Set your own Google Gemini Developer API key in `GOOGLE_API_KEY` and your Tavily key in `TAVILY_API_KEY`. Use the following values in that ignored local file (never commit keys):

```dotenv
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TIMEOUT_SECONDS=90
GEMINI_MAX_RETRIES=1
```

The remaining template settings should use the project defaults (384 dimensions, chunk size 220, overlap 40, retrieval top-k 3, 10 model steps and 15 tool calls). API model availability and quotas are account-dependent. The legacy temperature setting is not applied by the current model adapter.

### 3. Download pinned embedding weights and build the index

The loader intentionally uses cached weights, so cache the exact revision once before ingestion:

```powershell
python -c "from sentence_transformers import SentenceTransformer; from src.rag.constants import EMBEDDING_MODEL, EMBEDDING_REVISION; SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device='cpu', trust_remote_code=False, model_kwargs={'use_safetensors': True}); print('Pinned embedding model cached')"
python -m src.rag.ingestion --device auto
python -m src.rag.ingestion --device auto --verify-only
```

Use `--device cpu` on CPU-only hardware. The database is generated under the ignored `artifacts/chroma_db/` directory; source notes are tracked. Do not overwrite or delete an existing inconsistent index without first backing it up and investigating its metadata.

### 4. Isolated frontend environment

```powershell
if (-not (Test-Path .venv/frontend-env/Scripts/python.exe)) { python -m venv .venv/frontend-env }
& ".\.venv\frontend-env\Scripts\python.exe" -m pip install -r requirements-ui-lock.txt
& ".\.venv\frontend-env\Scripts\python.exe" -m pip check
```

Run these in **two terminals** at the repository root:

```powershell
# Terminal 1
.\.venv\Scripts\Activate.ps1
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

```powershell
# Terminal 2
& ".\.venv\frontend-env\Scripts\python.exe" -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Open [Research workspace](http://127.0.0.1:8501) or [API docs](http://127.0.0.1:8000/docs). Either server can be stopped with Ctrl+C. The API exposes `GET /health`, `GET /api/v1/evaluation` and `POST /api/v1/ask`. Health checks do not test provider quota or credentials. Both services should stay on loopback.

### 5. Try the agent

Select **Customised · TechMentor**, then ask:

> Using our local technical notes, retrieve the F1 score formula and calculate it for precision 0.80 and recall 0.60. Cite the supporting note.

The recorded real model run retrieved a relevant classification-metrics note, called the calculator in the following model step and returned about **0.6857**, with its source citation. See [example trace](docs/example_trace.md). This is a development example, not part of the benchmark.

## API example

The FastAPI service exposes the same runner through HTTP. The request below is a real model invocation and may consume provider quota.

```powershell
$body = @{ query = "Calculate 17 * 23."; prompt_variant = "customised" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/ask" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 600
```

Check the response's terminal `status`, not just HTTP 200. Local development uses a single worker and loopback URLs. Do not expose the service publicly.

## Tests and evaluation

Offline tests do not spend Gemini or Tavily quota. Use the backend environment:

```powershell
python -m pip check
python -m scripts.verify_release --files-only
python -m src.evaluation.dataset
python -m pytest -m "not live" -q --tb=short
python -m src.evaluation.runner --smoke
python -m src.observability.demo
& ".\.venv\frontend-env\Scripts\python.exe" -m frontend.ui_smoke
```

The trace demonstration uses a scripted model, retrieval fixture and real calculator, and should return 6 MiB. Once the local index is built and credentials configured, `python -m scripts.stage18_api_acceptance` runs a scripted-model HTTP integration with real local tools. Neither is a live benchmark.

The optional native live tests are `python -m pytest -m live -v`. They require real credentials and provider availability.

### Reproduce the benchmark (consumes Gemini quota)

The [benchmark](data/benchmarks/agent_benchmark_v1.json) contains all 30 queries and predefined expected statuses, tool ordering, evidence, numeric outcomes and qualitative rubrics (5 RAG, 5 calculator, 5 web, 10 multi-step, 5 robustness). The [fixture catalog](data/fixtures/web_fixtures_v1.json) supplies synthetic web evidence. At inference time, only the query and prompt strategy are passed to the agent, not the expected answer.

Use fresh run directories to retain the published experiment. Example of a paced batch:

```powershell
python -u -m src.evaluation.runner --live --variant baseline --run-dir artifacts/logs/evaluation/repro-baseline --max-cases 3
Start-Sleep -Seconds 75
python -u -m src.evaluation.runner --live --variant baseline --run-dir artifacts/logs/evaluation/repro-baseline --resume --max-cases 3
```

Continue paced batches until all 30 attempts have checkpoints. Repeat using `--variant customised` and a separate `repro-customised` directory at identical pacing. Exit code 2 can indicate an incomplete/paused run with checkpointed results; inspect the summary before continuing. Stop if model failures recur; don't discard existing failures or change settings mid-run. The 75-second delay helped on the original account but is not a universal rate-limit guarantee.

Assess every mechanically eligible response against its stored tool evidence and frozen rubric, set the `decision` (pass/fail) and `notes`, preserving the matching `case_sha256` in the generated private `review.json` (see [framework](docs/evaluation_framework.md)), then run:

```powershell
python -m src.evaluation.runner --review --run-dir artifacts/logs/evaluation/repro-baseline
python -m src.evaluation.runner --review --run-dir artifacts/logs/evaluation/repro-customised
```

A final pass requires mechanical and qualitative success; denominator = all 30 planned cases. Historical private checkpoints are not published. The repository provides their reviewed aggregate reports and per-case verdicts with checkpoint hashes, but not raw answers or logs. New model outputs and scores can differ.

## Repository guide

| Path | Purpose |
|---|---|
| `src/agent/`, `src/prompts/` | Conditional agent graph, validated state, prompts |
| `src/tools/`, `src/rag/` | Calculator, search, retrieval and index creation |
| `src/observability/` | Per-run trace writer and offline demo |
| `src/evaluation/` | Frozen dataset validator, scorer, resumable runner and reporting |
| `src/api/`, `frontend/` | Local HTTP API and Streamlit |
| `data/` | Tracked curated corpus, benchmark and synthetic fixtures |
| `artifacts/evaluation_results/` | Reviewed, shareable results |
| `tests/`, `scripts/` | Regression and integration checks |
| `docs/` | [Tracing](docs/agent_tracing.md), [dataset](docs/evaluation_dataset.md), [evaluation framework](docs/evaluation_framework.md), [API](docs/api.md), [frontend](docs/frontend.md), [release checklist](docs/release_checklist.md) |

## Known limitations

- R03 and R05 failed in both variants because retrieval did not find suitable supporting evidence. Customised M08 produced a correct numerical result but an invalid citation. Four baseline HTTP 429 failures are retained. The prompt comparison is confounded by differing provider availability and pacing.
- The corpus is narrow; cosine threshold/retrieval settings are heuristic. Initial model loading/index verification can be slow, and a full-document tokenizer-length diagnostic occurred before chunks were formed. The verified indexed chunks respected the selected model length.
- Tavily excerpts and synthetic fixtures do not prove the full underlying page is correct; the fixture evaluation does not measure live search accuracy.
- Model outputs are nondeterministic and subject to API/model changes, timeouts and rate limits. The benchmark is a small project-specific evaluation with AI-assisted qualitative review; it is not an independent general-purpose accuracy claim.
- Traces provide observable tool purposes, not private reasoning. Redaction is best effort. Do not enter sensitive data or publish private traces, model caches, credentials or the local database.
- This is a single-user, local application, not an authenticated or production-hardened service. Provider and client timeouts do not guarantee cancellation. Do not immediately re-submit on a timeout.
- A frontend-only math escaping fix passed the regression and AppTest handoff checks; arbitrary model-generated LaTeX is not guaranteed to render correctly.

## Release status and verification

Stages 1–19 have completed development and recorded local acceptance. The final documentation, release integrity checker and Windows CPU offline GitHub Actions workflow are prepared. As of the latest recorded checkpoint (20 December 2026), Stage 20 local release verification, GitHub publication, clean-clone dependency installation and GitHub Actions execution are still to be confirmed. No CI badge or hosted deployment is claimed.

Before committing, run `python -m scripts.verify_release --staged` after reviewing the selected files. Do not publish `.env`, virtual environments, generated Chroma data, model caches, private logs or raw benchmark checkpoints.

## AI usage and license

Development and code review were AI-assisted. Qualitative benchmark assessment was also AI-assisted and is disclosed above. The [license](LICENSE) governs the repository.
