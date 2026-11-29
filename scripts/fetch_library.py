"""Build data/ from eval/library.json: download, derive or generate every document and
check its sha256. Already-present files with the right hash are left alone.

    uv run python scripts/fetch_library.py                 # build and verify everything
    uv run python scripts/fetch_library.py --list          # "key<TAB>path" per document
    uv run python scripts/fetch_library.py --root DIR      # build under DIR instead of .
    uv run python scripts/fetch_library.py --seed DIR      # copy files from DIR when present

A document whose manifest sha256 is null is fetched once and its hash printed, so it can
be pinned; any other mismatch is an error (exit 2) and the file is not kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "eval" / "library.json"
MAX_BYTES = 200 * 1024 * 1024


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        n = 0
        headers = {"User-Agent": "figurefootnote-fetch-library"}
        with httpx.stream("GET", url, follow_redirects=True, timeout=120, headers=headers) as r:
            r.raise_for_status()
            for chunk in r.iter_bytes():
                n += len(chunk)
                if n > MAX_BYTES:
                    raise SystemExit(f"{url}: larger than {MAX_BYTES} bytes")
                tmp.write(chunk)
    shutil.move(tmp.name, dest)


def build(doc: dict, by_key: dict, root: Path, seed: Path | None = None) -> Path:
    dest = root / doc["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = doc["source"]
    if dest.is_file() and doc["sha256"] and sha256_of(dest) == doc["sha256"]:
        return dest
    if seed is not None and (seed / doc["path"]).is_file():  # a local copy, still verified
        shutil.copy(seed / doc["path"], dest)
        if not doc["sha256"] or sha256_of(dest) == doc["sha256"]:
            return dest
    if "url" in src:
        _download(src["url"], dest)
    elif "derived_from" in src:
        parent = build(by_key[src["derived_from"]], by_key, root, seed)
        subprocess.run(
            [sys.executable, str(REPO / src["script"]), str(parent), str(dest),
             "--pages", str(src["pages"]), "--dpi", str(src["dpi"])],
            check=True,
        )  # fmt: skip
    elif "generated" in src:
        sys.path.insert(0, str(REPO / "tests" / "fixtures"))
        import make_fixtures

        with tempfile.TemporaryDirectory() as d:
            made = make_fixtures.generate(Path(d))
            shutil.copy(made[Path(src["file"]).stem], dest)
    else:
        raise SystemExit(f"{doc['key']}: unknown source {src}")
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--seed", help="directory to copy already-downloaded files from")
    args = ap.parse_args(argv)
    docs = json.loads(MANIFEST.read_text())["documents"]
    root = Path(args.root)
    if args.list:
        for d in docs:
            print(f"{d['key']}\t{root / d['path']}")
        return 0
    by_key = {d["key"]: d for d in docs}
    bad = 0
    for d in docs:
        path = build(d, by_key, root, Path(args.seed) if args.seed else None)
        got = sha256_of(path)
        if d["sha256"] is None:
            print(f"UNPINNED {d['key']}: sha256 {got} ({path.stat().st_size} bytes) - pin it")
        elif got != d["sha256"]:
            print(f"MISMATCH {d['key']}: expected {d['sha256']}, got {got}", file=sys.stderr)
            path.unlink()
            bad += 1
        else:
            print(f"ok       {d['key']}: {path}")
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
