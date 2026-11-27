-- Post-review fixes for stage 1.

-- Indexes used on every page view (links by build) and by deletes/GC (FK lookups).
CREATE INDEX IF NOT EXISTS element_links_build_id_idx ON element_links (build_id);
CREATE INDEX IF NOT EXISTS element_links_to_element_id_idx ON element_links (to_element_id);
CREATE INDEX IF NOT EXISTS elements_crop_artifact_id_idx ON elements (crop_artifact_id);
CREATE INDEX IF NOT EXISTS pages_render_artifact_id_idx ON pages (render_artifact_id);

-- New ingest outcomes:
--   stale_pipeline: same bytes, but the existing build came from a different pipeline
--   rejected:       bad input (not a PDF, too large, invalid key, ...)
--   ready:          built and valid, but not activated (an older version of the document)
ALTER TABLE ingest_requests DROP CONSTRAINT IF EXISTS ingest_requests_outcome_check;
ALTER TABLE ingest_requests ADD CONSTRAINT ingest_requests_outcome_check CHECK (outcome IN
    ('new_version', 'rebuilt', 'duplicate', 'stale_pipeline', 'ready', 'failed', 'rejected'));

-- New build status 'ready': validated and finished, but not activated because it is
-- for an older version of its document. Never reaped; activate with `builds activate`.
ALTER TABLE builds DROP CONSTRAINT IF EXISTS builds_status_check;
ALTER TABLE builds ADD CONSTRAINT builds_status_check CHECK (status IN
    ('staging', 'validated', 'ready', 'active', 'superseded', 'failed', 'abandoned'));
