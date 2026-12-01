-- Hybrid policy search (Stage 6): accent-folded text for full-text
-- search (customers often type without diacritics) next to the embedding.
-- Additive only; 0001 is never edited.

ALTER TABLE policy_chunks ADD COLUMN IF NOT EXISTS section_index text;
ALTER TABLE policy_chunks ADD COLUMN IF NOT EXISTS search_text text NOT NULL DEFAULT '';
ALTER TABLE policy_chunks ADD COLUMN IF NOT EXISTS search_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('simple', search_text)) STORED;
CREATE INDEX IF NOT EXISTS policy_chunks_search_tsv_idx ON policy_chunks USING gin (search_tsv);
CREATE INDEX IF NOT EXISTS policy_chunks_version_model_idx
    ON policy_chunks (policy_version, embedding_model);

-- The corpus is a few dozen sections, so exact distance search is fast enough.
-- An HNSW index needs a fixed dimension; once the model is fixed, add e.g.:
-- CREATE INDEX policy_chunks_e5_small_hnsw ON policy_chunks
--     USING hnsw ((embedding::vector(384)) vector_cosine_ops)
--     WHERE embedding_model = 'e5-small-int8';

INSERT INTO schema_migrations (version) VALUES ('0002_policy_search') ON CONFLICT DO NOTHING;
