-- Stage 1: documents, versions, builds, pages, evidence elements, artifacts.
-- Stage 2 will add representations, embeddings and full-text search in a new migration.
-- Statuses are text + CHECK rather than enum types so later migrations can extend them.

CREATE EXTENSION IF NOT EXISTS vector;  -- validated now, used from stage 2

-- A logical document. `key` is a stable slug (from --document-key or the source name).
CREATE TABLE documents (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    key         text NOT NULL UNIQUE CHECK (key ~ '^[a-z0-9][a-z0-9._-]{0,127}$'),
    title       text,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- Exact bytes of one PDF. Content-addressed: the same bytes are one version, whatever
-- name or URL they arrive under.
CREATE TABLE document_versions (
    id                 uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id        uuid NOT NULL REFERENCES documents(id),
    sha256             char(64) NOT NULL UNIQUE,
    byte_size          bigint NOT NULL CHECK (byte_size > 0),
    page_count         int NOT NULL CHECK (page_count > 0),
    source_object_key  text NOT NULL,
    source_uri         text NOT NULL,
    pdf_metadata       jsonb NOT NULL DEFAULT '{}',
    imported_at        timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON document_versions (document_id);

-- One extraction run over one version. Rows written by a build are invisible to
-- readers until the build becomes the document's active build.
CREATE TABLE builds (
    id                    uuid PRIMARY KEY,
    document_version_id   uuid NOT NULL REFERENCES document_versions(id),
    status                text NOT NULL CHECK (status IN
                            ('staging', 'validated', 'active', 'superseded', 'failed', 'abandoned')),
    pipeline_version      text NOT NULL,
    pipeline_fingerprint  text NOT NULL,
    parser_name           text NOT NULL,
    parser_version        text NOT NULL,
    pipeline_options      jsonb NOT NULL,   -- options + component versions
    ocr_engine            text,
    conversion_status     text,             -- parser's own status (e.g. success, partial_success)
    stats                 jsonb NOT NULL DEFAULT '{}',
    validation            jsonb,
    error                 text,
    started_at            timestamptz NOT NULL DEFAULT now(),
    heartbeat_at          timestamptz NOT NULL DEFAULT now(),
    finished_at           timestamptz,
    activated_at          timestamptz
);
CREATE INDEX ON builds (document_version_id);
CREATE INDEX ON builds (status);

-- The single pointer readers follow. Swapping it is one row update in one transaction.
CREATE TABLE active_builds (
    document_id   uuid PRIMARY KEY REFERENCES documents(id),
    build_id      uuid NOT NULL UNIQUE REFERENCES builds(id),
    activated_at  timestamptz NOT NULL DEFAULT now()
);

-- Stored objects produced by a build (renders, crops, parser output, manifest).
CREATE TABLE artifacts (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    build_id      uuid NOT NULL REFERENCES builds(id) ON DELETE CASCADE,
    kind          text NOT NULL CHECK (kind IN ('page_render', 'crop', 'parser_json', 'manifest')),
    object_key    text NOT NULL UNIQUE,
    content_type  text NOT NULL,
    byte_size     bigint NOT NULL,
    sha256        char(64) NOT NULL,
    width_px      int,
    height_px     int,
    created_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ON artifacts (build_id);

-- Coordinates: PDF points, top-left origin, in the *displayed* page space
-- (after /Rotate is applied). width_pt/height_pt are displayed sizes.
CREATE TABLE pages (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    build_id            uuid NOT NULL REFERENCES builds(id) ON DELETE CASCADE,
    page_no             int NOT NULL CHECK (page_no >= 1),
    width_pt            double precision NOT NULL,
    height_pt           double precision NOT NULL,
    rotation            int NOT NULL CHECK (rotation IN (0, 90, 180, 270)),
    mediabox            double precision[] NOT NULL,  -- [l, b, r, t], unrotated user space
    coord_space         text NOT NULL DEFAULT 'pdf_pt_displayed_topleft',
    text_layer_chars    int NOT NULL,          -- chars in the PDF's own text layer
    raw_text            text NOT NULL DEFAULT '',  -- text layer, kept even if parsing fails
    parser_text_cells   int NOT NULL DEFAULT 0,
    parser_ocr_cells    int NOT NULL DEFAULT 0,
    text_source         text NOT NULL CHECK (text_source IN ('pdf_text', 'ocr', 'mixed', 'none')),
    extraction_status   text NOT NULL CHECK (extraction_status IN
                            ('ok', 'empty', 'parser_failed', 'render_failed')),
    status_detail       text,
    render_artifact_id  uuid REFERENCES artifacts(id),
    render_dpi          int,
    UNIQUE (build_id, page_no)
);

-- Evidence elements: one parser item x one provenance region. Multi-page items become
-- several parts sharing source_ref. `seq` is the build-wide reading order.
CREATE TABLE elements (
    id                 uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    build_id           uuid NOT NULL REFERENCES builds(id) ON DELETE CASCADE,
    page_id            uuid NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    seq                int NOT NULL,
    kind               text NOT NULL,   -- normalised kind (paragraph, heading, table, picture, ...)
    source_label       text,            -- parser's own label
    source_ref         text,            -- parser's item reference, e.g. '#/tables/0'
    part_index         int NOT NULL DEFAULT 0,
    content_layer      text NOT NULL DEFAULT 'body',
    bbox_l             double precision,
    bbox_t             double precision,
    bbox_r             double precision,
    bbox_b             double precision,
    text               text NOT NULL DEFAULT '',
    payload            jsonb NOT NULL DEFAULT '{}',  -- table cells, picture child texts, ...
    extraction_method  text NOT NULL,
    crop_artifact_id   uuid REFERENCES artifacts(id),
    crop_status        text NOT NULL CHECK (crop_status IN
                           ('cropped', 'page_fallback', 'failed', 'not_applicable')),
    UNIQUE (build_id, seq)
);
CREATE INDEX ON elements (page_id);
CREATE INDEX ON elements (build_id, kind);

-- Relations between elements (table -> its caption, table -> footnote, ...).
-- method says whether the parser asserted it or a documented heuristic inferred it.
CREATE TABLE element_links (
    build_id         uuid NOT NULL REFERENCES builds(id) ON DELETE CASCADE,
    from_element_id  uuid NOT NULL REFERENCES elements(id) ON DELETE CASCADE,
    to_element_id    uuid NOT NULL REFERENCES elements(id) ON DELETE CASCADE,
    relation         text NOT NULL CHECK (relation IN ('caption', 'footnote', 'reference')),
    method           text NOT NULL,
    PRIMARY KEY (from_element_id, to_element_id, relation)
);

-- Audit trail of every ingest attempt (also the source of duplicate-import counts).
CREATE TABLE ingest_requests (
    id                   bigserial PRIMARY KEY,
    created_at           timestamptz NOT NULL DEFAULT now(),
    source_uri           text NOT NULL,
    sha256               char(64),
    document_id          uuid REFERENCES documents(id),
    document_version_id  uuid REFERENCES document_versions(id),
    build_id             uuid,  -- no FK: abandoned builds may be garbage-collected
    outcome              text NOT NULL CHECK (outcome IN
                             ('new_version', 'rebuilt', 'duplicate', 'failed')),
    detail               text
);
