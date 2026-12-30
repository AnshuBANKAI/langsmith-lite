CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Async ingest queue (drained with SELECT ... FOR UPDATE SKIP LOCKED)
CREATE TABLE ingest_queue (
    id              BIGSERIAL PRIMARY KEY,
    project_id      TEXT NOT NULL,
    payload         JSONB NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'processing', 'done', 'failed')),
    attempts        INT NOT NULL DEFAULT 0,
    next_attempt_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_error      TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_ingest_queue_claim
    ON ingest_queue (next_attempt_at, id)
    WHERE status = 'pending';

-- 2. Spans (OpenTelemetry GenAI attribute shape)
CREATE TABLE spans (
    span_id                     TEXT PRIMARY KEY,          -- client-generated for idempotency
    trace_id                    TEXT NOT NULL,
    parent_span_id              TEXT,
    project_id                  TEXT NOT NULL,
    name                        TEXT NOT NULL,             -- e.g. "chat gemini-3.5-flash-lite"
    kind                        TEXT NOT NULL              -- llm | tool | retrieval | chain
                                CHECK (kind IN ('llm', 'tool', 'retrieval', 'chain')),
    status                      TEXT NOT NULL DEFAULT 'ok' -- ok | error
                                CHECK (status IN ('ok', 'error')),
    start_time                  TIMESTAMPTZ NOT NULL,
    end_time                    TIMESTAMPTZ NOT NULL,
    latency_ms                  DOUBLE PRECISION NOT NULL,

    -- Pinned OTel GenAI conventions
    gen_ai_system               TEXT,                      -- e.g. "gemini"
    gen_ai_request_model        TEXT,
    gen_ai_usage_input_tokens   INT NOT NULL DEFAULT 0,
    gen_ai_usage_output_tokens  INT NOT NULL DEFAULT 0,
    cached_input_tokens         INT NOT NULL DEFAULT 0,
    reasoning_tokens            INT NOT NULL DEFAULT 0,

    -- Shadow / actual cost tracking
    billing_tier                TEXT NOT NULL DEFAULT 'free'
                                CHECK (billing_tier IN ('free', 'paid')),
    cost_usd                    NUMERIC(12, 8),
    price_table_version         TEXT,

    -- Redacted payloads & metadata
    input_data                  JSONB,
    output_data                 JSONB,
    attributes                  JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_message               TEXT,

    -- Link back to eval runs (if this trace came from an experiment)
    experiment_id               UUID,
    dataset_example_id          UUID,

    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_spans_trace_id ON spans (trace_id);
CREATE INDEX idx_spans_project_time ON spans (project_id, start_time DESC);
CREATE INDEX idx_spans_experiment ON spans (experiment_id) WHERE experiment_id IS NOT NULL;

-- 3. Datasets & immutable snapshot versions
CREATE TABLE datasets (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id  TEXT NOT NULL,
    name        TEXT NOT NULL,
    description TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (project_id, name)
);

CREATE TABLE dataset_examples (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_id      UUID NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    group_key       TEXT,                                  -- optional cluster id for clustered SE
    input_data      JSONB NOT NULL,
    expected_output JSONB,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    source_trace_id TEXT,                                  -- set when promoted from a failing trace
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE dataset_versions (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_id   UUID NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    example_ids  UUID[] NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (dataset_id, content_hash)
);

-- 4. Experiments & resumable runs
CREATE TABLE experiments (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id         TEXT NOT NULL,
    dataset_version_id UUID NOT NULL REFERENCES dataset_versions(id),
    name               TEXT NOT NULL,
    variant_label      TEXT NOT NULL,                      -- e.g. "A" or "B" / git SHA
    model              TEXT NOT NULL,
    config             JSONB NOT NULL DEFAULT '{}'::jsonb, -- prompt hash, temperature, etc.
    status             TEXT NOT NULL DEFAULT 'running'
                       CHECK (status IN ('running', 'completed', 'failed')),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE experiment_runs (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    experiment_id UUID NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    example_id    UUID NOT NULL REFERENCES dataset_examples(id) ON DELETE CASCADE,
    trial         INT NOT NULL DEFAULT 1,
    trace_id      TEXT,
    output_data   JSONB,
    latency_ms    DOUBLE PRECISION,
    cost_usd      NUMERIC(12, 8),
    input_tokens  INT NOT NULL DEFAULT 0,
    output_tokens INT NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'completed'
                  CHECK (status IN ('completed', 'error')),
    error_message TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (experiment_id, example_id, trial)              -- enables safe resume on quota hit
);

-- 5. Deterministic & LLM-judge scores
CREATE TABLE scores (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id           UUID NOT NULL REFERENCES experiment_runs(id) ON DELETE CASCADE,
    scorer_name      TEXT NOT NULL,                        -- e.g. "json_valid", "faithfulness"
    scorer_type      TEXT NOT NULL CHECK (scorer_type IN ('code', 'llm_judge', 'human')),
    value            DOUBLE PRECISION NOT NULL,            -- normalized 0.0 to 1.0
    passed           BOOLEAN,
    reason           TEXT,
    judge_model      TEXT,
    position_swapped BOOLEAN NOT NULL DEFAULT FALSE,       -- tracks Technique 02 order swap
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, scorer_name)
);

CREATE INDEX idx_scores_run_id ON scores (run_id);

-- Anshu Sharma 