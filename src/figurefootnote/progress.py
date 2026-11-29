"""Ingest progress, reported from deep inside the pipeline without threading a callback
through every signature (like a logger: a no-op unless someone listens).

    with progress.listening(callback):      # the worker, or `ingest -v`
        ingestor.ingest(...)                # pipeline code calls progress.report(...)

    callback(phase, done, total)            phase: parse | pages | validate | figures |
                                            describe | index | activate

`done`/`total` are counts within the phase (pages staged, figures classified, figure
descriptions finished, chunks embedded), or None when the phase has no count (Docling
parses the whole PDF in one call). A failing callback is logged and never fails a build.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from collections.abc import Callable, Iterator

log = logging.getLogger(__name__)

PHASES = ("parse", "pages", "validate", "figures", "describe", "index", "activate")

Callback = Callable[[str, int | None, int | None], None]
_listener: contextvars.ContextVar[Callback | None] = contextvars.ContextVar(
    "ff_progress", default=None
)


@contextlib.contextmanager
def listening(callback: Callback) -> Iterator[None]:
    token = _listener.set(callback)
    try:
        yield
    finally:
        _listener.reset(token)


def report(phase: str, done: int | None = None, total: int | None = None) -> None:
    cb = _listener.get()
    if cb is None:
        return
    try:
        cb(phase, done, total)
    except Exception:
        log.exception("progress callback failed (ignored)")
