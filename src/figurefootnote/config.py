"""Runtime configuration. Every field can be set with an FF_-prefixed env var or .env.

Secrets (provider API keys) are SecretStr: they never appear in repr(), logs or the
CLI's JSON output. Put them only in .env (gitignored), never in compose.yaml or code.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["openai", "anthropic", "gemini", "vllm", "ollama"]
HOSTED_PROVIDERS = ("openai", "anthropic", "gemini")

# Resolved commit of docling-project/docling-layout-heron used for stage 1. docling
# 2.154.0 defaults to revision "main" (a moving ref), so we pin the commit explicitly.
LAYOUT_HERON_COMMIT = "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
# Stage 2 models, pinned by commit (resolved 2026-11-28). docling loads the figure
# classifier at revision "main", so like the layout model it needs an explicit commit.
FIGURE_CLASSIFIER_COMMIT = "f859dfbff5c9916cd996942d4b0db7fa25808220"
BGE_BASE_COMMIT = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
# Docling requests its table model by tag; this is the commit the tag resolved to when the
# pipeline was built and measured. `figurefootnote models verify` fails if the tag moves.
TABLE_MODEL_REF = "v2.3.0"
TABLE_MODEL_COMMIT = "fc0f2d45e2218ea24bce5045f58a389aed16dc23"


class Settings(BaseSettings):
    # env_ignore_empty: an empty line such as `FF_VLM_PROVIDER=` means "not set".
    model_config = SettingsConfigDict(
        env_prefix="FF_", env_file=".env", extra="ignore", env_ignore_empty=True
    )

    # Postgres (metadata, active-build pointers). The API connects read-only.
    database_url: str = "postgresql://ff:ff@127.0.0.1:5432/figurefootnote"
    api_db_pool_max: int = 4  # per API process

    # S3-compatible object store (SeaweedFS in Compose).
    s3_endpoint: str = "http://127.0.0.1:8333"
    s3_access_key: str = "ff-dev-access"
    s3_secret_key: str = "ff-dev-secret"
    s3_bucket: str = "figurefootnote"
    s3_region: str = "us-east-1"

    # Fetching. fetch_timeout_s bounds the whole download, not just each read.
    max_pdf_bytes: int = 200 * 1024 * 1024
    max_pages: int = 500
    fetch_timeout_s: float = 60.0

    # Rendering and cropping
    render_dpi: int = 144
    crop_padding_pt: float = 4.0

    # Parsing (Docling). OCR runs only on layout regions without a usable PDF text
    # layer (Docling's pdf-aware mode). "none" disables OCR entirely.
    ocr_engine: Literal["rapidocr", "auto", "none"] = "rapidocr"
    ocr_lang: list[str] = []
    docling_timeout_s: float = 900.0
    docling_threads: int = 4
    layout_model_revision: str = LAYOUT_HERON_COMMIT

    # Validation and activation
    bbox_tolerance_pt: float = 2.0
    max_dropped_bbox_rate: float = 0.2  # hard ceiling for any build
    gate_tolerance: float = 0.02  # allowed rate increase vs the active build

    # --- LLM / VLM providers (used from stage 2 on; unused in stage 1) -------------------
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    vlm_provider: Provider | None = None  # stage 2: figure descriptions at ingest
    vlm_model: str | None = None
    answer_provider: Provider | None = None  # stage 3: cited answers
    answer_model: str | None = None
    # 0.2.0: models the /ask page may pick from, "provider:model,provider:model". The
    # FF_ANSWER_PROVIDER:FF_ANSWER_MODEL pair is always first and the default.
    answer_models: str = ""
    vllm_base_url: str = "http://127.0.0.1:8001/v1"  # stage 4
    ollama_base_url: str = "http://127.0.0.1:11434"  # stage 4
    local_only: bool = False  # True: never send document data to a hosted provider

    # --- Stage 2: figure enrichment ----------------------------------------------------
    figure_classifier_model: str = "docling-project/DocumentFigureClassifier-v2.5"
    figure_classifier_revision: str = FIGURE_CLASSIFIER_COMMIT
    vlm_model_revision: str = ""  # hosted models are pinned by a dated model ID instead
    vlm_max_concurrency: int = 4
    vlm_max_calls_per_run: int = 150
    vlm_max_cost_per_run: float | None = None  # needs both prices below
    vlm_price_input_per_mtok: float | None = None  # USD per 1M input tokens, if known
    vlm_price_output_per_mtok: float | None = None
    vlm_timeout_s: float = 90.0
    vlm_reasoning_effort: str = "low"  # sent to reasoning models; empty = omit
    vlm_min_area_pt2: float = 2500.0  # smaller figures are not described (~50x50 pt)
    vlm_skip_classes: list[str] = [
        "logo", "icon", "signature", "stamp", "qr_code", "bar_code",
    ]  # fmt: skip

    # --- Stage 2: index and retrieval --------------------------------------------------
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_revision: str = BGE_BASE_COMMIT
    embedding_batch_size: int = 16
    embedding_threads: int = 4
    index_generated_descriptions: bool = True  # False: ablation without VLM descriptions
    fts_config: str = "english"
    fts_match: Literal["any", "all"] = "any"  # any: OR of the question's terms
    retrieval_top_n: int = 50  # per list, before fusion
    rrf_k: int = 60
    # exact: scan the active index versions' vectors (btree on index_version_id, then sort).
    # hnsw: approximate; measured to lose recall once several index versions share the
    # graph (identical vectors from reindexes), see docs/reports/stage-2.md.
    dense_search: Literal["exact", "hnsw"] = "exact"
    hnsw_ef_search: int = 100
    context_text_tokens: int = 2000
    context_images: int = 4

    # --- Stage 3: cited answers (provider/model above; dated model ID = pinned) ----------
    answer_reasoning_effort: str = "medium"  # sent to reasoning models; empty = omit
    answer_top_k: int = 8  # evidence items per question
    answer_image_max_px: int = 1600  # longest side of an image sent to the model
    answer_max_calls_per_run: int = 150  # HTTP attempts per CLI/eval run (retries count)
    answer_max_logical_calls: int = 2  # per question: the answer and one repair
    answer_max_attempts_per_call: int = 3  # HTTP attempts within one logical request
    answer_max_concurrent: int = 2  # answer calls in flight per backend per API process
    answer_max_waiting: int = 4  # API requests allowed to wait for a slot (beyond: 429)
    answer_queue_timeout_s: float = 10.0  # longest wait for a slot (beyond: 429)
    answer_deadline_s: float = 180.0  # API: wall time for one answer's provider calls
    answer_max_calls_per_day: int | None = None  # API: provider calls per rolling 24 h
    answer_timeout_s: float = 120.0  # per HTTP attempt
    answer_max_question_chars: int = 2000
    answer_max_cost_per_run: float | None = None  # needs both prices below
    answer_price_input_per_mtok: float | None = None
    answer_price_output_per_mtok: float | None = None

    # --- 0.2.0: changes from the web UI -----------------------------------------------
    # Upload and delete in the browser. There is no login: keep the port on localhost
    # (Compose binds 127.0.0.1) or set this to false on a shared host.
    ui_allow_changes: bool = True
    upload_max_mb: int = 100  # per uploaded PDF

    def key_for(self, provider: str) -> SecretStr | None:
        """API key for a hosted provider, or None if local-only mode or no key is set."""
        if provider not in HOSTED_PROVIDERS or self.local_only:
            return None
        return getattr(self, f"{provider}_api_key")


@lru_cache
def get_settings() -> Settings:
    return Settings()
