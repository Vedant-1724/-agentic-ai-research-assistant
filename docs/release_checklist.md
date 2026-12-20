# Release verification and reproducibility

The existing agent, prompts, frozen corpus/benchmark/fixtures, evaluated dependency
lock and original reviewed results are not changed for publication. The release
manifest records the already observed fingerprints and the verified frontend/API
revision. The release script checks matching bytes (normalising CRLF for text) or
canonical JSON, not model quality.

## Local gate

Run from the repository root with the backend environment activated:

```powershell
python -m scripts.verify_release
python -m src.evaluation.dataset
python -m pip check
python -m pytest -m "not live" -q --tb=short
& ".\.venv\frontend-env\Scripts\python.exe" -m pip check
& ".\.venv\frontend-env\Scripts\python.exe" -m frontend.ui_smoke
```

Expected engineering reference: 452 offline tests passed, four live tests
deselected, 45 subtests passed and all 13 UI checks passed. No provider requests
are required for these checks. Preserve the original 30+30 case evaluation.

## Before publishing

- Ensure the repository contains the source, corpus, benchmark, fixtures,
  reports, documented example trace, actual dependency locks and README.
- Exclude .env, credentials, virtual environments, model caches, raw logs,
  generated Chroma index, unreviewed screenshots and personal development trackers.
- Review all staged filenames and changes. Run
  `python -m scripts.verify_release --staged` before committing. The built-in
  audit is best effort, checks the entire Git index, known credential values and
  expected immutable files, and does not replace manual review or a history audit
  for an existing repository. It never prints credential values.
- Inspect existing workflows and remote history before pushing. Do not force-push.
- For a fresh clone, run the README installation and offline commands. The
  separate Windows CPU workflow is a clean-environment check, not a rerun of
  the original GPU benchmark; confirm its result in GitHub Actions after pushing.
- Confirm the intended repository URL can be accessed by the milestone reviewer.
  Public visibility is appropriate only if you have permission to share the task
  materials. For a private repo, grant the reviewer access.

## Submission criteria

Required agent: real autonomous retrieval followed by calculator; three registered
tools. AI-6 customisation: versioned specialised prompt. AI-7: 30 expected-outcome
cases per variant, reviewed scores 70% and 90%. Tracing: persistent observable
tool events and sanitised example. Reproducibility: documented setup, locked
dependencies, tests, public reports, working repository URL.

GitHub publication, CI execution and clean-clone validation are release activities,
not assumed successful based on the local development transcript.
