-- Chatbot database (separate from the website DB): Stage 2, step 5.
-- Never edit this file once it has run on a shared environment; add 0002_... instead.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version    text PRIMARY KEY,
    applied_at timestamptz NOT NULL DEFAULT now()
);

-- Policy documents rendered from data/policies/*.md with GET /policies/public (Stage 6).
-- The embedding dimension depends on the model chosen in Stage 6 (e5-small 384,
-- e5-base 768, bge-m3 1024), so the column is untyped here and the HNSW index
-- is created by the Stage 6 migration once the model is fixed.
CREATE TABLE IF NOT EXISTS policy_chunks (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    doc             text        NOT NULL,              -- file name, e.g. huy_va_doi_lich
    section         text        NOT NULL,              -- markdown heading path
    chunk_index     int         NOT NULL CHECK (chunk_index >= 0),
    policy_version  text        NOT NULL,              -- GET /policies/public .version
    template_hash   text        NOT NULL,              -- sha256 of the template file
    decisions       text[]      NOT NULL DEFAULT '{}', -- source decision codes, e.g. {D8,D34}
    content         text        NOT NULL,
    content_tsv     tsvector    GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED,
    embedding_model text,
    embedding       vector,
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (policy_version, doc, chunk_index)
);
CREATE INDEX IF NOT EXISTS policy_chunks_version_idx ON policy_chunks (policy_version);
CREATE INDEX IF NOT EXISTS policy_chunks_tsv_idx ON policy_chunks USING gin (content_tsv);

-- Conversation state when Redis is not available (same SessionStore interface, Stage 8).
CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id  text PRIMARY KEY,
    user_ref    text,                                   -- pseudonym from Go, never a real id
    state       jsonb       NOT NULL DEFAULT '{}'::jsonb, -- PII already masked
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now(),
    expires_at  timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_sessions_expires_idx ON chat_sessions (expires_at);

-- One row per turn, anonymised (Stage 8, step 5). Retention is decided by T6;
-- until then there is no automatic deletion job.
CREATE TABLE IF NOT EXISTS chat_logs (
    id                 bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id         text        NOT NULL,            -- X-Request-ID from Go
    session_id         text        NOT NULL,
    user_ref           text,
    turn_index         int         NOT NULL CHECK (turn_index >= 0),
    created_at         timestamptz NOT NULL DEFAULT now(),
    message_redacted   text        NOT NULL,            -- PII masked before insert
    reply_redacted     text        NOT NULL,
    intent             text,
    intent_confidence  real CHECK (intent_confidence BETWEEN 0 AND 1),
    slots              jsonb       NOT NULL DEFAULT '{}'::jsonb,
    tools              text[]      NOT NULL DEFAULT '{}',
    website_error_code text,                            -- e.g. rentals.too_many_unpaid_holds
    used_llm           boolean     NOT NULL DEFAULT false,
    llm_rounds         smallint    NOT NULL DEFAULT 0 CHECK (llm_rounds BETWEEN 0 AND 3),
    fallback           boolean     NOT NULL DEFAULT false, -- template used after LLM error/timeout
    guardrail_blocked  boolean     NOT NULL DEFAULT false, -- number check rejected a draft
    booking_step       text,
    booking_prefill    boolean     NOT NULL DEFAULT false,
    latency_ms         int         NOT NULL CHECK (latency_ms >= 0),
    llm_latency_ms     int CHECK (llm_latency_ms >= 0),
    policy_version     text,
    model_version      text        NOT NULL,
    feedback           smallint CHECK (feedback IN (-1, 1)),
    UNIQUE (session_id, turn_index)
);
CREATE INDEX IF NOT EXISTS chat_logs_created_idx ON chat_logs (created_at);
CREATE INDEX IF NOT EXISTS chat_logs_session_idx ON chat_logs (session_id, turn_index);
CREATE INDEX IF NOT EXISTS chat_logs_intent_idx ON chat_logs (intent, created_at);

INSERT INTO schema_migrations (version) VALUES ('0001_init') ON CONFLICT DO NOTHING;
