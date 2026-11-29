-- Stage 3: named collections (a search/answer scope) and stored, validated answers.
--
--   collections ─< collection_documents >─ documents
--   answers ─< answer_citations                (one row per validated citation)
--
-- Answers are derived records. They pin the build and index version of every document in
-- scope and store the evidence package exactly as it was sent (text hashes and artifact
-- IDs, not image bytes). Element IDs appear only inside jsonb and in the nullable
-- answer_citations.element_id, so garbage-collecting a build never deletes an answer.

CREATE TABLE collections (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    key         text NOT NULL UNIQUE CHECK (key ~ '^[a-z0-9][a-z0-9._-]{0,127}$'),
    title       text,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE collection_documents (
    collection_id  uuid NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    document_id    uuid NOT NULL REFERENCES documents(id),
    added_at       timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (collection_id, document_id)
);
CREATE INDEX ON collection_documents (document_id);

CREATE TABLE answers (
    id                      uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    -- request
    question                text NOT NULL,
    question_norm_sha256    text NOT NULL CHECK (question_norm_sha256 ~ '^[0-9a-f]{64}$'),
    scope                   jsonb NOT NULL,           -- {"documents": [...], "collection": k}
    mode                    text NOT NULL,            -- retrieval mode
    source                  text NOT NULL CHECK (source IN ('cli', 'api', 'eval')),
    -- pinned versions: document_key -> {build_id, index_version_id}
    pinned                  jsonb NOT NULL DEFAULT '{}',
    -- the evidence package exactly as sent (E1..En), and its hash
    evidence                jsonb NOT NULL DEFAULT '[]',
    evidence_sha256         text NOT NULL CHECK (evidence_sha256 ~ '^[0-9a-f]{64}$'),
    -- provider
    provider                text NOT NULL DEFAULT '',
    model                   text NOT NULL DEFAULT '',
    model_reported          text,                     -- what the provider says it ran
    prompt_version          text NOT NULL DEFAULT '',
    answer_settings         jsonb NOT NULL DEFAULT '{}',
    answer_settings_sha256  text NOT NULL CHECK (answer_settings_sha256 ~ '^[0-9a-f]{64}$'),
    -- result
    status                  text NOT NULL CHECK (status IN (
                                'answered', 'answered_with_warnings', 'insufficient_evidence',
                                'citation_failed', 'no_evidence', 'policy_blocked',
                                'budget_exceeded', 'provider_error')),
    answer_text             text,                     -- prose with [E#] markers
    output                  jsonb,                    -- raw model JSON (last attempt)
    validation              jsonb,                    -- full validation report
    -- operations
    usage                   jsonb,
    cost_estimate           numeric(12, 6),
    latency_ms              int,
    attempts                int NOT NULL DEFAULT 0,   -- HTTP attempts, retries included
    error                   text,
    created_at              timestamptz NOT NULL DEFAULT now(),
    -- Only completed eval answers are served from the cache; policy, budget and provider
    -- errors are always retried, and CLI/API answers are never cache hits.
    cached                  boolean GENERATED ALWAYS AS (
                                source = 'eval' AND status IN ('answered',
                                'answered_with_warnings', 'insufficient_evidence',
                                'citation_failed')) STORED
);
CREATE INDEX ON answers (created_at);
-- The eval answer cache. All six columns are NOT NULL, so distinct NULLs cannot defeat it.
CREATE UNIQUE INDEX answers_eval_cache ON answers (question_norm_sha256, evidence_sha256,
    provider, model, prompt_version, answer_settings_sha256) WHERE cached;

CREATE TABLE answer_citations (
    answer_id          uuid NOT NULL REFERENCES answers(id) ON DELETE CASCADE,
    claim_ord          int NOT NULL,                  -- claim index in the model output
    marker             text NOT NULL CHECK (marker ~ '^E[0-9]+$'),
    evidence_ord       int NOT NULL,                  -- position in answers.evidence
    element_id         uuid REFERENCES elements(id) ON DELETE SET NULL,  -- NULL for pages
    document_id        uuid NOT NULL REFERENCES documents(id),
    build_id           uuid NOT NULL,                 -- pinned; no FK, builds may be GC'd
    page_no            int NOT NULL,
    bbox               double precision[],            -- [l, t, r, b] in PDF points, or NULL
    kind               text NOT NULL CHECK (kind IN ('passage', 'table', 'figure', 'page')),
    derived            boolean NOT NULL DEFAULT false,
    quote              text,
    quote_verified     boolean,                       -- NULL: no quote (visual evidence)
    numbers_supported  boolean,
    PRIMARY KEY (answer_id, claim_ord, marker)
);
CREATE INDEX ON answer_citations (element_id);
