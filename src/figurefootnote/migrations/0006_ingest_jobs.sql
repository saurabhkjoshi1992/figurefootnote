-- 0.2.0: PDFs uploaded in the browser are ingested by a separate worker process
-- (`figurefootnote worker`). One row per upload; the worker claims queued rows with
-- FOR UPDATE SKIP LOCKED and writes its progress here, which the library page polls.
--
--   queued ─► running ─► done | failed
--     │          └─► interrupted   (worker gone: heartbeat older than 2 min)
--     └─► cancelled                (only while queued; a running parse cannot be stopped)
--
-- document_key is plain text, not a foreign key: a job outlives a deleted document.

CREATE TABLE ingest_jobs (
    id                 uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    status             text NOT NULL DEFAULT 'queued'
                       CHECK (status IN ('queued', 'running', 'done', 'failed',
                                         'interrupted', 'cancelled')),
    -- the upload
    filename           text NOT NULL,
    upload_object_key  text NOT NULL,
    sha256             text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    bytes              bigint NOT NULL CHECK (bytes > 0),
    page_count         int,
    -- what was asked
    document_key       text CHECK (document_key ~ '^[a-z0-9][a-z0-9._-]{0,127}$'),
    title              text,
    describe_figures   boolean NOT NULL DEFAULT true,
    -- progress (phase: parse | pages | validate | figures | describe | index | activate)
    phase              text,
    done               int,
    total              int,
    phase_started_at   timestamptz,
    heartbeat_at       timestamptz,
    worker             text,
    -- outcome
    result             jsonb,
    error              text,
    created_at         timestamptz NOT NULL DEFAULT now(),
    started_at         timestamptz,
    finished_at        timestamptz
);
CREATE INDEX ON ingest_jobs (created_at) WHERE status = 'queued';
CREATE INDEX ON ingest_jobs (created_at DESC);
