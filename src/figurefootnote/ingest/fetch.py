"""Get PDF bytes from a local path or an http(s) URL, with size and type checks."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx

PDF_MAGIC = b"%PDF-"


class FetchError(ValueError):
    pass


KEY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,127}$")  # same rule as the documents.key CHECK


def validate_document_key(key: str) -> str:
    if not KEY_RE.fullmatch(key):
        raise FetchError(
            f"invalid --document-key {key!r}: use lowercase letters, digits, '.', '_' or '-' "
            f"(e.g. {slugify(key, 'my-document')!r})"
        )
    return key


def name_hint(name: str) -> str:
    """Default document name from a file or URL segment: strip only a .pdf suffix.

    Path.stem would cut at the last dot, so '1706.03762v7' and '1706.01234' would both
    become '1706' and collide.
    """
    return re.sub(r"\.pdf$", "", name.strip(), flags=re.IGNORECASE)


@dataclass
class FetchedPdf:
    path: Path  # local file holding the bytes
    sha256: str
    byte_size: int
    source_uri: str  # what the user gave us (absolute path or URL)
    name_hint: str  # file name minus .pdf, used to derive a default document key
    temporary: bool  # True when we downloaded into a temp file

    def cleanup(self) -> None:
        if self.temporary:
            self.path.unlink(missing_ok=True)


def slugify(text: str, fallback: str) -> str:
    text = re.sub(r"[^\w.]+", "-", text)  # separators (incl. Unicode dashes) first
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-._")[:100]
    return slug or fallback


def _hash_file(path: Path) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
    return h.hexdigest(), n


def _check_magic(path: Path) -> None:
    with path.open("rb") as f:
        head = f.read(1024)
    # The spec allows junk before the header; accept it within the first 1 KiB.
    if PDF_MAGIC not in head:
        raise FetchError(f"not a PDF (no {PDF_MAGIC!r} header): {path}")


def fetch_pdf(source: str, *, max_bytes: int, timeout_s: float) -> FetchedPdf:
    parsed = urlparse(source)
    if parsed.scheme in ("http", "https"):
        return _download(source, max_bytes=max_bytes, timeout_s=timeout_s)
    if parsed.scheme not in ("", "file"):
        raise FetchError(f"unsupported source scheme: {parsed.scheme!r}")
    path = Path(unquote(parsed.path) if parsed.scheme == "file" else source).expanduser()
    if not path.is_file():
        raise FetchError(f"no such file: {path}")
    size = path.stat().st_size
    if size == 0 or size > max_bytes:
        raise FetchError(f"file size {size} outside (0, {max_bytes}] bytes")
    _check_magic(path)
    sha, n = _hash_file(path)
    return FetchedPdf(path, sha, n, str(path.resolve()), name_hint(path.name), temporary=False)


def _download(url: str, *, max_bytes: int, timeout_s: float) -> FetchedPdf:
    fd, tmp_name = tempfile.mkstemp(prefix="ff-fetch-", suffix=".pdf")
    os.close(fd)  # we reopen by path below
    tmp = Path(tmp_name)
    h, n = hashlib.sha256(), 0
    deadline = time.monotonic() + timeout_s  # bounds the whole download
    try:
        with (
            httpx.Client(follow_redirects=True, max_redirects=5, timeout=timeout_s) as client,
            client.stream("GET", url, headers={"User-Agent": "figurefootnote-ingest"}) as r,
        ):
            r.raise_for_status()
            declared = int(r.headers.get("content-length") or 0)
            if declared > max_bytes:
                raise FetchError(f"content-length {declared} exceeds {max_bytes}")
            with tmp.open("wb") as f:
                for chunk in r.iter_bytes():
                    if time.monotonic() > deadline:
                        raise FetchError(f"download exceeded {timeout_s:.0f}s")
                    n += len(chunk)
                    if n > max_bytes:
                        raise FetchError(f"download exceeds {max_bytes} bytes")
                    h.update(chunk)
                    f.write(chunk)
        if n == 0:
            raise FetchError("empty download")
        _check_magic(tmp)
    except httpx.HTTPError as e:
        tmp.unlink(missing_ok=True)
        raise FetchError(f"download failed: {e}") from e
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    hint = name_hint(Path(unquote(urlparse(url).path)).name) or "download"
    return FetchedPdf(tmp, h.hexdigest(), n, url, hint, temporary=True)
