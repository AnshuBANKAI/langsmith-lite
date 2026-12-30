# LangSmith Lite

A lightweight, self-hosted **LLM observability and statistical evaluation platform** inspired by LangSmith. Built to catch quality, cost, and latency regressions **before they ship**.

**Core rule:** *Same dataset snapshot, paired diffs, error bars.* A change smaller than its confidence interval is noise, not a regression.

---

## Features

- **Non-blocking Tracing SDK (`@trace`):** Wraps LLM, tool, retrieval, and chain calls with nested spans via Python `contextvars`, pinned OpenTelemetry GenAI attribute names (`gen_ai.request.model`, token usage), client-side secret redaction, and background batch export (never crashes the host app).
- **Async `202` Ingest + Postgres Queue:** `POST /v1/ingest` authenticates via `X-API-Key`, enqueues into PostgreSQL, and returns `202 Accepted` immediately. A background worker drains rows with `FOR UPDATE SKIP LOCKED` and upserts idempotently (`ON CONFLICT (span_id) DO NOTHING`).
- **Effective-Date Shadow Costing:** Tracks paid-tier API rates from a versioned `config/price_table.yaml` (including cached/reasoning tokens and scheduled rate updates) so cost regressions remain visible even on Gemini's free tier.
- **Reproducible, Resumable Evaluations:** Promote failing traces straight into datasets (`POST /v1/datasets/{id}/from-trace/{trace_id}`), freeze immutable **SHA-256 snapshots**, and run A vs B experiments with pacing, `429` exponential backoff, and per-example resume.
- **Statistical Regression Math & Bias-Mitigated Judge:** Deterministic scorers run first (`contains_keywords`, `json_valid`, `exact_match`), followed by an optional pairwise **LLM-as-judge** with `(A, B)` / `(B, A)` position swapping. Computes paired differences (`B − A`), 95% CIs, cluster-robust standard errors (`group_key`), and **p50/p95** latency and cost deltas.
- **GitHub Actions CI Gate & Zero-Build UI:** `.github/workflows/eval-gate.yml` calls `POST /v1/ci/check`, posts the Markdown diff table on PRs, and blocks merges on `fail`. A single-file dashboard is served directly at `http://localhost:8000/`.

---

## Architecture

```mermaid
flowchart LR
  App["App / rag-notebook"] --> SDK["@trace SDK (redact + batch)"]
  SDK --> Ingest["POST /v1/ingest (202)"]
  Ingest --> Queue[("ingest_queue")]
  Queue --> Worker["writer.py (SKIP LOCKED + price_table)"]
  Worker --> Spans[("spans (idempotent)")]
  Spans --> UI["Dashboard UI (/)"]
  Spans --> Dataset["Datasets + SHA-256 Snapshots"]
  Dataset --> Runner["Eval Runner (A vs B)"]
  Runner --> Scorers["Code Checks + Swapped Judge"]
  Scorers --> Gate["POST /v1/ci/check (PR Gate)"]
```

---

## Sample PR Gate Output (Live Gemini Run)

Run on `gemini-3.5-flash-lite` across 10 paired support-QA examples (`billing`, `auth`, and `api` clusters, snapshot `410ef016-b680-415d-97af-e67212e3c71f`):

### LangSmith Lite Eval Gate: **FAIL** (`v1-baseline` vs `v2-casual`)

| Metric | A | B | Diff (B − A) | 95% CI / p95 Δ | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| `contains_keywords` | 0.933 | 0.433 | −0.500 | [−0.598, −0.402] | regression |
| latency p50 / p95 (ms) | 1814.0 / 5795.6 | 1183.9 / 4682.1 | −630.2 / −1113.5 | p95 −19.21% | — |
| cost p50 / p95 ($) | 0.00010 / 0.00012 | 0.00004 / 0.00005 | −0.00006 / −0.00007 | p95 −56.16% | — |

- `[FAIL] contains_keywords regressed by -0.5000 (95% CI [-0.5980, -0.4020])`

`v2-casual` looked faster (−19.21% p95) and cheaper (−56.16% p95), yet the gate caught and blocked a 50-point quality regression well outside sampling noise.

---

## Quickstart

### 1. Start PostgreSQL (host port `5433`)
```bash
docker compose up -d
```
*(Applies `migrations/001_init.sql` automatically on first boot.)*

### 2. Install dependencies & configure `.env`
```bash
python -m venv venv
# Windows PowerShell: .\venv\Scripts\Activate.ps1
# macOS/Linux: source venv/bin/activate
python -m pip install -r server/requirements.txt python-dotenv
```

Create `.env` in the repo root (already gitignored):
```env
LSL_DATABASE_URL=postgresql://lsl:lsl_dev_password@localhost:5433/langsmith_lite
LSL_API_KEY=dev-key
LSL_PRICE_TABLE_PATH=config/price_table.yaml
GEMINI_API_KEY=your_free_gemini_api_key
DEMO_MODEL=gemini-3.5-flash-lite
RUN_JUDGE=0
```

### 3. Run unit tests
```bash
# PowerShell: $env:PYTHONPATH="."
pytest tests/ -v
```
Verifies paired diffs, noise detection, cluster-robust SE, percentiles, CI verdicts, and effective-date shadow pricing (`7 passed`).

### 4. Start API + UI and Span Writer (two terminals)
```bash
# Terminal 1: API + Dashboard (http://localhost:8000 | Docs: /docs)
python -m uvicorn server.app.main:app --reload --port 8000

# Terminal 2: Background Span Writer
python -m server.app.worker.writer
```

### 5. Run the Gemini A/B demo
```bash
python examples/demo_app/run_demo.py
```
Set `RUN_JUDGE=1` in `.env` to also execute the position-swapped pairwise LLM judge on 5 paired examples.

---

## Instrumenting Another App (e.g., `rag-notebook`)

Create a shared `app/tracer.py` inside your external app:
```python
import sys
sys.path.append(r"E:\langsmith_lite")

from sdk.langsmith_lite.client import LangSmithLiteClient
from sdk.langsmith_lite.decorators import trace

lsl = LangSmithLiteClient(
    endpoint="http://localhost:8000",
    api_key="dev-key",
    project_id="rag-notebook",
)
```

Decorate your pipeline functions:
```python
from app.tracer import lsl, trace

@trace(lsl, kind="retrieval", name="hybrid_search_rrf")
def retrieve(...): ...

@trace(lsl, kind="llm", system="gemini", model="gemini-3.5-flash-lite")
def generate(...): ...

@trace(lsl, kind="chain", name="rag_query")
def rag_query(...): ...
```

Open **http://localhost:8000**, enter `rag-notebook` as the `project_id`, and click **Refresh Traces** to inspect the nested span tree.

---

## Project Structure

```text
langsmith_lite/
├── .github/workflows/eval-gate.yml   # GitHub Actions PR regression gate
├── config/price_table.yaml           # Date-versioned shadow pricing
├── migrations/001_init.sql           # Postgres schema (8 tables)
├── sdk/langsmith_lite/               # client.py, decorators.py, otel_attrs.py, redact.py
├── server/app/
│   ├── main.py                       # FastAPI + CORS + serves ui/index.html at /
│   ├── config.py                     # Pydantic Settings (.env)
│   ├── db.py                         # psycopg_pool.ConnectionPool
│   ├── routes/                       # ingest.py, traces.py, datasets.py, ci.py
│   ├── worker/                       # writer.py (SKIP LOCKED), pricing.py
│   └── eval/                         # runner.py, scorers.py, judge.py, stats.py, comparator.py
├── examples/demo_app/                # 10-example Gemini demo (run_demo.py + seed_dataset.jsonl)
├── tests/                            # test_stats.py, test_pricing.py
├── ui/index.html                     # Zero-build Trace Explorer & A/B Gate UI
└── docker-compose.yml                # PostgreSQL 16 (port 5433)
```

---

## Design Note: Why Build This?

In production, adopting **LangSmith** (managed SaaS) or **Langfuse** (open-source self-hosted) is usually the right choice. I built LangSmith Lite to deeply understand the core internals—async `202` ingestion, `SKIP LOCKED` queues, idempotent tracing, effective-date shadow pricing, statistical paired-diff eval math, judge bias mitigation, and CI regression gating.

## Screenshots

> */langsmith-lite/screenshort/rag-Notebook.pngscreenshots of your `http://localhost:8000` **Trace Tree** (`rag-notebook`) and /langsmith-lite/screenshort/langsmith-lite tracer.png**A/B Regression Gate (`FAIL`)** table.*


## Created by Anshu Sharma
