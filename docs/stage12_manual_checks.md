# Stage 12A | Manual development checks

Run from the project root with the activated virtual environment.

```powershell
python -m scripts.stage12_manual_checks
```

The script runs six scripted scenarios through the real LangGraph runner. The
calculator and local retrieval components use the existing production tools.
The web-search response is a synthetic fixture. The script does not call Gemini
or Tavily, change dependencies, download weights or rebuild the vector index.

| ID | Scenario | Expected outcome |
|---|---|---|
| M01 | Calculator | 711 |
| M02 | RAG | F1 formula with a real local classification-metrics citation |
| M03 | Dependent calculation | Retrieve the formula, then calculate F1 ≈ 0.685714285714 with a real citation |
| M04 | Out-of-domain retrieval | Successful search with zero accepted passages and an explicit limitation |
| M05 | Division by zero | Structured tool error, partial agent response, no invented result |
| M06 | Web fixture | 120 batches with a synthetic fixture citation |

Each check compares the response to the persistent trace for that run. The
report is saved in the ignored logs directory with a unique filename.
Initial local retrieval may take longer because the process loads the cached
embedding model and validates the index. Subsequent retrievals reuse the cache.
An existing index or cache problem is reported for investigation. Do not
rebuild automatically.

These fixed development queries are excluded from Stage 13's held-out cases.
The scripted model demonstrates integration and evidence-dependent data flow.
A passing development report does not establish live model intelligence,
autonomy, accuracy or benchmark performance. Stage 12B remains pending until
the live provider is resolved.
