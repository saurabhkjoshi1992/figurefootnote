# figurefootnote application image (API + ingestion CLI). CPU-only.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" HF_HOME=/models/hf

# libgl/glib: required by opencv (pulled in by the OCR stack)
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

WORKDIR /app
# Dependencies first, from the lock file only, so this heavy layer (torch, docling, ...) is
# rebuilt only when pyproject.toml or uv.lock change. README.md is needed only to build the
# project itself (hatchling reads it as package metadata), so it is copied with the source.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 app && mkdir -p /models && chown app /models
USER app
EXPOSE 8000
CMD ["figurefootnote", "serve", "--host", "0.0.0.0", "--port", "8000"]
