# Example: dependent retrieval and calculation

This is a **human-readable excerpt transcribed from the successful live acceptance
console output on 18 December 2026**, not a raw trace file or a scoring case.
The recorded model selected the tools without a scripted model.

| Run field | Observed value |
|---|---|
| Model | gemini-3.5-flash-lite |
| Terminal state | completed |
| Elapsed | 45.259 s |
| Acceptance checks | 9/9 passed |
| Tool action 1 | retrieve_documents — success |
| Tool action 2 | calculator — success |
| Trace integrity | passed |

## Observable tool actions

1. **retrieve_documents**  
   Input: `{"query":"F1 score formula precision recall"}`  
   Purpose: retrieve relevant local technical notes.  
   Output summary: 3 results; the classification metrics note supported the F1 formula.

2. **calculator**  
   Input: `{"expression":"2 * 0.80 * 0.60 / (0.80 + 0.60)"}`  
   Purpose: perform the requested mathematical calculation using the formula and supplied inputs.  
   Output: `0.6857142857142857`.

The answer reported **0.6857** and cited
`[KB:classification_metrics-106744e657aa50943c5a6620]`.
The acceptance report confirmed that retrieval preceded calculation, the citation
was valid, the answer value was correct, both tools succeeded and the trace was intact.
The model's private reasoning is neither recorded nor reconstructed here.

A separate live Streamlit demonstration on 20 December also completed the F1 query:
77.26 s, 3 model steps, 2 successful tool calls, 8,418 reported tokens. Its answer
included the same supporting note. These demonstrations are separate from evaluation.

## Generate your own safe example

```powershell
python -m src.observability.demo
```

This deterministic, API-free demo uses a scripted model, a retrieval fixture and
the actual calculator to produce 6 MiB. It prints the location of the generated JSONL
trace. See [trace design](agent_tracing.md) for the event schema, privacy boundaries
and options. Review generated traces before sharing any excerpts.
