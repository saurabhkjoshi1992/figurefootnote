-- Stage 2: derived figure annotations, searchable index versions, embeddings, FTS.
--
--   annotation_results                     cache of model outputs, keyed by crop hash; no build
--   builds ─< element_annotations >─ annotation_results
--   builds ─< index_versions ─< representations ─< representation_evidence >─ elements
--                             └< embeddings_768
--   active_indexes: document_id → index_version_id    (what search reads)
--
-- Element IDs change on every rebuild; annotation_results does not, because it is keyed
-- by the sha256 of the crop PNG that was sent to the model.

-- One model output for one crop image. Build-independent, never deleted by GC.
CREATE TABLE annotation_results (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    input_sha256    char(64) NOT NULL,
    task            text NOT NULL CHECK (task IN ('classification', 'description')),
    provider        text NOT NULL,
    model           text NOT NULL,
    model_revision  text NOT NULL DEFAULT '',
    prompt_version  text NOT NULL DEFAULT '',
    status          text NOT NULL CHECK (status IN ('ok', 'failed')),
    output          jsonb NOT NULL DEFAULT '{}',
    error           text,
    latency_ms      int,
    usage           jsonb,            -- provider-reported token usage, verbatim
    cost_estimate   numeric(12, 6),   -- only when prices are configured; else NULL
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (input_sha256, task, provider, model, model_revision, prompt_version)
);

-- Which result applies to which element of which build (or why none does).
CREATE TABLE element_annotations (
    build_id    uuid NOT NULL REFERENCES builds(id) ON DELETE CASCADE,
    element_id  uuid NOT NULL REFERENCES elements(id) ON DELETE CASCADE,
    task        text NOT NULL CHECK (task IN ('classification', 'description')),
    result_id   uuid REFERENCES annotation_results(id),
    status      text NOT NULL CHECK (status IN ('ok', 'failed', 'skipped_policy',
                    'skipped_capability', 'skipped_budget', 'skipped_filter')),
    detail      text,
    cache_hit   boolean NOT NULL DEFAULT false,
    created_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (element_id, task)
);
CREATE INDEX ON element_annotations (build_id);
CREATE INDEX ON element_annotations (result_id);

-- One searchable index over one build. Rows of a non-active index are never read by search.
CREATE TABLE index_versions (
    id                  uuid PRIMARY KEY,
    build_id            uuid NOT NULL REFERENCES builds(id) ON DELETE CASCADE,
    status              text NOT NULL CHECK (status IN
                            ('staging', 'ready', 'active', 'superseded', 'failed', 'abandoned')),
    chunker_version     text NOT NULL,
    embedding_model     text NOT NULL,
    embedding_revision  text NOT NULL,
    dim                 int NOT NULL,
    query_instruction   text NOT NULL,
    fts_config          regconfig NOT NULL,
    stats               jsonb NOT NULL DEFAULT '{}',
    validation          jsonb,
    error               text,
    created_at          timestamptz NOT NULL DEFAULT now(),
    finished_at         timestamptz,
    activated_at        timestamptz
);
CREATE INDEX ON index_versions (build_id);
CREATE INDEX ON index_versions (status);

-- Searchable text, always derived from evidence. fts_config is stored on the row because
-- a generated column can only read its own row; to_tsvector(regconfig, text) is immutable.
CREATE TABLE representations (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    index_version_id    uuid NOT NULL REFERENCES index_versions(id) ON DELETE CASCADE,
    page_id             uuid NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    ord                 int NOT NULL,
    kind                text NOT NULL CHECK (kind IN
                            ('prose_chunk', 'table_rows', 'page_text', 'visual')),
    text                text NOT NULL,
    fts_config          regconfig NOT NULL,
    tsv                 tsvector GENERATED ALWAYS AS (to_tsvector(fts_config, text)) STORED,
    method              text NOT NULL,
    token_count         int NOT NULL,
    derived_from_model  text,          -- non-null when generated text is included
    meta                jsonb NOT NULL DEFAULT '{}',  -- heading path, row ranges, split part
    UNIQUE (index_version_id, ord)
);
CREATE INDEX ON representations USING gin (tsv);
CREATE INDEX ON representations (page_id);

-- Which evidence elements a representation covers (search results group by these).
CREATE TABLE representation_evidence (
    representation_id  bigint NOT NULL REFERENCES representations(id) ON DELETE CASCADE,
    element_id         uuid NOT NULL REFERENCES elements(id) ON DELETE CASCADE,
    ord                int NOT NULL,
    PRIMARY KEY (representation_id, element_id)
);
CREATE INDEX ON representation_evidence (element_id);

-- Dense vectors, one per representation. Sized to bge-base-en-v1.5 (768-d); a model with
-- another dimension needs a new table through a migration (deliberately rare and explicit).
CREATE TABLE embeddings_768 (
    representation_id  bigint PRIMARY KEY REFERENCES representations(id) ON DELETE CASCADE,
    index_version_id   uuid NOT NULL REFERENCES index_versions(id) ON DELETE CASCADE,
    embedding          vector(768) NOT NULL
);
CREATE INDEX ON embeddings_768 (index_version_id);
CREATE INDEX ON embeddings_768 USING hnsw (embedding vector_cosine_ops);

-- The pointer search follows. Swapped in the same transaction as active_builds.
CREATE TABLE active_indexes (
    document_id       uuid PRIMARY KEY REFERENCES documents(id),
    index_version_id  uuid NOT NULL UNIQUE REFERENCES index_versions(id),
    activated_at      timestamptz NOT NULL DEFAULT now()
);
