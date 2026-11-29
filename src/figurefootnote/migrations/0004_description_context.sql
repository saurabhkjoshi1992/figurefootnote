-- Stage 3, step 0: the description cache is keyed on the prompt context (decision B).
--
-- A figure description depends on what the model was shown: the crop *and* the caption,
-- nearest heading and printed text sent with it. context_sha256 fingerprints those three
-- (canonical JSON, page number excluded); context keeps what was sent, page included, for
-- audit and for reporting what changed. Classification is image-only and keeps ''.
--
-- text rather than char(64): '' in a char(64) column is stored blank-padded, which would
-- leak 64 spaces into every read of an image-only key.

ALTER TABLE annotation_results ADD COLUMN context_sha256 text NOT NULL DEFAULT ''
    CHECK (context_sha256 = '' OR context_sha256 ~ '^[0-9a-f]{64}$');
ALTER TABLE annotation_results ADD COLUMN context jsonb;

-- The 0003 UNIQUE was auto-named (and truncated to 63 characters by Postgres).
ALTER TABLE annotation_results
    DROP CONSTRAINT IF EXISTS annotation_results_input_sha256_task_provider_model_model_r_key;
ALTER TABLE annotation_results ADD CONSTRAINT annotation_results_cache_key UNIQUE
    (input_sha256, task, provider, model, model_revision, prompt_version, context_sha256);

-- ok_stale_context: the figure's context changed and no new call could be made, so the
-- newest ok description of the same image, model and prompt is attached as a fallback.
ALTER TABLE element_annotations DROP CONSTRAINT IF EXISTS element_annotations_status_check;
ALTER TABLE element_annotations ADD CONSTRAINT element_annotations_status_check CHECK (status IN
    ('ok', 'ok_stale_context', 'failed', 'skipped_policy', 'skipped_capability',
     'skipped_budget', 'skipped_filter'));
