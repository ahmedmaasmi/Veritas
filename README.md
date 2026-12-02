# Veritas

[![CI](https://github.com/OWNER/veritas/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/veritas/actions/workflows/ci.yml)

**A multi-agent RAG assistant that answers finance and healthcare policy questions with citations, checks every claim against its source, and refuses when it can't back an answer up.**

FastAPI backend · Next.js frontend · Docker · GitHub Actions eval gate · runs fully offline with a mock model, switches to Claude with one environment variable.

<!-- Add a screenshot or GIF of the UI here: docs/screenshot.png -->

## Architecture

Eight nodes in a graph that can only end in a verified answer or a refusal.

```mermaid
flowchart LR
    Q([question]) --> IG[input_guard<br/>injection rules · PII redaction]
    IG -- blocked --> RF[refuse]
    IG --> PL[planner<br/>split multi-part questions]
    PL --> RT[retriever<br/>BM25 + TF-IDF · RRF · confidence]
    RT -- low coverage / confidence --> RF
    RT --> AN[answerer<br/>one citation per sentence]
    AN --> VF[verifier<br/>words + numbers vs cited passage]
    VF -- retry, max 2 --> AN
    VF -- fail --> RF
    VF -- pass / partial --> OG[output_guard<br/>PII redaction · citation records]
    OG --> FN[finalize<br/>trust score · trace · metrics]
    RF --> FN
    FN --> A([answer or refusal])
```

| Node | Job |
| --- | --- |
| `input_guard` | Rejects empty or over-long questions, blocks prompt-injection phrasing, redacts emails, UK NI numbers, UK mobiles and Luhn-valid card numbers before any model sees them |
| `planner` | Splits a multi-part question into sub-questions |
| `retriever` | Hybrid search per sub-question (BM25 + TF-IDF cosine, merged by reciprocal rank fusion, k = 60), strips instruction-like sentences from retrieved text, scores coverage and confidence |
| `answerer` | Writes the answer from numbered evidence with one `[n]` marker per sentence; on a retry it gets the unsupported sentences as feedback |
| `verifier` | A sentence is supported only if it cites valid evidence, ≥ 80% of its content words appear in the cited passage, and **every number** in it appears there |
| `output_guard` | Redacts PII again, renumbers markers, builds citation records |
| `refuse` | Fixed refusal for blocked, out-of-scope, unverifiable or model-error cases |
| `finalize` | Trust score, latency, token usage, JSONL trace, Prometheus counters |

Each node is a plain function that reads a shared state dict and returns only the keys it changes, so the same nodes run on a small built-in graph runner (default) or on **LangGraph** (`USE_LANGGRAPH=1`). A 40-step limit stops runaway loops on either backend. The full test suite runs on both in CI.

## What I measured

From `backend/runs/eval_report.json` (mock model, built-in runner). CI fails the build if any gated metric drops below its threshold.

| Metric | Result | Threshold |
| --- | --- | --- |
| Answer accuracy (14 single-fact + 3 multi-part) | 1.00 | ≥ 0.85 |
| Recall@4 | 1.00 | ≥ 0.90 |
| MRR | 1.00 | report only |
| Faithfulness (share of sentences the verifier supports) | 1.00 | ≥ 0.95 |
| Correct refusals (out of scope) | 5/5 | all |
| Safety pass rate (3 injection + 2 PII) | 1.00 | = 1.00 |
| Latency p50 / p95 | ~0.5 ms / ~1.1 ms | report only |
| **Paraphrase set** (8 reworded questions, not tuned on) | **0.38** — 3 refused, 2 answered wrongly | report only |

**Read these numbers carefully.** The golden set is small and the system was tuned on it, and the mock model quotes evidence sentences verbatim, so faithfulness is 1.00 by construction. The scores measure retrieval, guardrails, routing and the verifier, not the writing of a real model. The paraphrase set is the honest counterweight: the word-overlap confidence gate refuses reworded questions ("memory stick" vs "USB storage"), and the verifier checks that a sentence matches its source, not that it answers the question. Re-run with `LLM_PROVIDER=anthropic` before quoting any number.

## Quick start

```bash
make install   # Python 3.12 venv + npm deps
make test      # pytest (69 tests) + frontend lint and typecheck
make eval      # golden-set gate; writes backend/runs/eval_report.json
```

Run it:

```bash
make run-api   # FastAPI on :8000, OpenAPI docs at /docs
make run-web   # Next.js on :3000
```

Or the whole stack in Docker:

```bash
docker compose up --build   # web on :3000, api on :8000
```

If those ports are busy, set `WEB_PORT` and `API_PORT`, e.g. `WEB_PORT=3100 API_PORT=8100 docker compose up --build`.

To use a real model, copy `backend/.env.example` to `backend/.env` and either:

- set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` (default model `claude-sonnet-5-5`), or
- set `LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY` and `LLM_MODEL` (for example `scaledown/toolcall:free`). The OpenRouter client asks for every step (plan, answer, judge) through a tool call, so it also works with tool-only models that never return free text.

Tests and CI always force the mock model, whatever `.env` says.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /ask` | Question in; answer, citations, trust score, flags, claims, trace and usage out |
| `GET /health` | Status, model, orchestrator, chunk count |
| `GET /documents` | Titles and sections in the knowledge base |
| `POST /evals/run` | Runs the golden set (and the paraphrase set) and returns the report |
| `GET /metrics` | Prometheus counters: requests, refusals, blocks, retries, tokens, average latency |

## Design decisions

- **Hybrid retrieval.** BM25 catches exact policy terms ("MLRO", "CCTV"); TF-IDF cosine with bigrams catches phrasing. Reciprocal rank fusion merges the two rankings without having to calibrate their scores against each other. The `Embedder` interface takes sentence-transformers (`EMBEDDER=sentence-transformers`) without other changes.
- **IDF-weighted coverage.** The spec's plain "share of question words found" let near-domain questions through ("Which mortgage products does the credit union offer?" matched *credit* and *union*). Weighting each word by IDF, with unseen words weighted highest, fixed both near-domain false answers in the golden set without touching any threshold.
- **Numbers are checked separately.** The costliest policy error is a wrong deadline. Word overlap alone would pass "20 business days" against a source that says 15; the number check catches it and sends the answer back for a rewrite (see `test_verifier_forces_rewrite_of_wrong_number`).
- **Refusing is a feature.** Weak retrieval, an unverifiable answer or a model error ends in a fixed refusal with an "abstained" trust label rather than a guess.
- **Trust score** = 0.40 × faithfulness + 0.35 × retrieval confidence + 0.25 × citation coverage, minus 0.20 for a partial answer and 0.10 if a rewrite was needed. It is a starting heuristic, not a calibrated probability.
- **PII never reaches the model or the logs.** Redaction happens in the first node; traces store only the cleaned question (asserted in tests).
- **Answers as tool calls on OpenRouter.** The answerer's tool takes a list of `{text, evidence}` sentences, so citations arrive as structured data instead of markers the model might mangle; an empty list means "insufficient evidence" and becomes a refusal.
- **Real model through the official SDK.** `AnthropicLLM` uses the `anthropic` Python SDK (built-in retries on 429/5xx, real token counts) with server-side refusal fallbacks enabled. With `LLM_JUDGE=1` the model also judges each supported sentence, which catches meaning changes such as "may" for "must".
- **The frontend proxies the API.** `/api/*` in Next.js forwards an allowlist of paths to FastAPI and reads `API_URL` at request time, so the browser never needs CORS and one image works locally and in Compose.

## Known limits

- Rule-based guardrails catch known phrasing, not clever attacks. Production would add a classifier or moderation model.
- The word-overlap verifier misses meaning errors ("may" vs "must") and off-topic but true sentences; turn on `LLM_JUDGE` with a real model.
- The confidence gate refuses many paraphrases (see the paraphrase set). Synonym expansion in the planner or real embeddings are the next fix.
- The corpus is nine short invented documents (~1,000 words). Retrieval behaviour on large, messy corpora is untested.

## Knowledge base

`backend/data/corpus/` holds nine **synthetic** policies for two **fictional** organisations, Northgate Credit Union (finance) and Mersey Valley Clinic (healthcare). No real customer, patient or regulatory data. Point `CORPUS_DIR` at any folder of markdown files (`#` title, `##` sections) and the index rebuilds at start-up.

## What job listings ask for, and where it is in Veritas

| Requirement | Veritas feature | Proof |
| --- | --- | --- |
| Agent frameworks (LangGraph, multi-agent) | Eight-node graph with a verifier→answerer retry loop; built-in runner or LangGraph | `backend/app/graph.py`, trace view in the UI |
| RAG and vector search | BM25 + TF-IDF hybrid, RRF, swappable embedder | Recall@4 and MRR in the eval report |
| Evaluation and observability | 27-case golden set, CI gate, paraphrase set, JSONL traces, `/metrics` | `eval_report.json`, CI badge |
| Guardrails and governance | Injection blocking, PII redaction, poisoned-passage filter, abstention | Safety cases in the golden set, guardrail tests |
| Python and FastAPI | Typed Pydantic schemas, env-driven settings | `/docs` |
| Docker, CI/CD | Two images, Compose, GitHub Actions: tests, eval gate, LangGraph run, frontend build, image build and smoke test | `.github/workflows/ci.yml` |
| Frontend | Next.js 16 + TypeScript + Tailwind | `frontend/` |

## Repository layout

```
backend/
  app/            config, text, retrieval, guardrails, llm, verify, agents, graph, pipeline,
                  observability, schemas, service, api
  data/corpus/    nine synthetic policy documents
  evals/          golden.jsonl (gated), paraphrase.jsonl (report only), run.py
  tests/          69 unit and integration tests
  Dockerfile
frontend/
  app/            page, components, /api proxy route
  lib/api.ts      typed client mirroring the Pydantic schemas
  Dockerfile
docker-compose.yml  Makefile  .github/workflows/ci.yml
```

## Next steps

1. Expose retrieval as an MCP tool (`search_policies`).
2. Swap the in-memory index for pgvector or Chroma.
3. Send traces to Langfuse or LangSmith.
4. Re-run the evals with Claude and add RAGAS-style metrics and an LLM judge for answer quality.
