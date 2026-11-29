"""Retrieval evaluation: labelled questions in, reproducible metrics report out.

The dataset is JSONL read from a path given on the command line (normally under eval/);
runtime code never imports from eval/. One line per question:

  {"id": "q017", "question": "...", "scope": {"documents": ["key"]},
   "gold": [{"document": "key", "page": 8, "bbox": [l, t, r, b], "kind": "table"}],
   "split": "dev", "reviewed": false}

Gold evidence is a page plus an optional region (PDF points, top-left origin), so labels
survive rebuilds. Matching:
  page level    a result on the gold document and page
  region level  a non-page result on that page whose bbox overlaps the gold bbox with
                containment >= REGION_THRESHOLD, i.e. intersection / min(area) — a
                figure result containing a gold sub-region, or a gold table containing a
                passage, both count; whole-page results never count at region level.
                Gold without a bbox: region level = page level.
Recall@k is hit@k: a question counts if any of its gold items is matched in the top k.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

REGION_THRESHOLD = 0.5
KS = (1, 5, 10, 20)
SPLITS = ("dev", "held_out")


def load_dataset(path: Path, *, allow_held_out: bool = False) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    items = []
    for n, line in enumerate(raw.decode().splitlines(), start=1):
        if not line.strip():
            continue
        q = json.loads(line)
        for k in ("id", "question", "gold"):
            if k not in q:
                raise ValueError(f"{path}:{n}: missing {k!r}")
        for g in q["gold"]:
            b = g.get("bbox")
            if b is not None and (len(b) != 4 or b[2] <= b[0] or b[3] <= b[1]):
                raise ValueError(f"{path}:{n}: gold bbox must be [l, t, r, b] with r>l, b>t")
        split = q.get("split", "dev")
        if split not in SPLITS:
            raise ValueError(f"{path}:{n}: unknown split {split!r}")
        if split == "held_out" and not allow_held_out:
            raise PermissionError(
                f"{path}:{n}: held-out question {q['id']}; held-out evaluation is reserved "
                "for stage 5 (pass --allow-held-out to override)"
            )
        items.append(q)
    return items, hashlib.sha256(raw).hexdigest()


def containment(a: list[float], b: list[float]) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    area = lambda x: max(x[2] - x[0], 0) * max(x[3] - x[1], 0)  # noqa: E731
    denom = min(area(a), area(b))
    return (iw * ih) / denom if denom > 0 else 0.0


def matches(result: dict, gold: dict, level: str) -> bool:
    if result["document_key"] != gold["document"] or result["page_no"] != gold["page"]:
        return False
    if level == "page" or not gold.get("bbox"):
        return True
    if result["kind"] == "page" or not result.get("bbox"):
        return False  # whole pages and region-less evidence never count at region level
    return containment(result["bbox"], gold["bbox"]) >= REGION_THRESHOLD


def score_question(results: list[dict], gold: list[dict]) -> dict:
    out: dict = {}
    for level in ("page", "region"):
        hit_ranks = [
            i for i, r in enumerate(results, start=1) if any(matches(r, g, level) for g in gold)
        ]
        first = hit_ranks[0] if hit_ranks else None
        for k in KS:
            out[f"{level}_recall@{k}"] = 1.0 if first is not None and first <= k else 0.0
        out[f"{level}_first_rank"] = first
        out[f"{level}_mrr@10"] = 1.0 / first if first is not None and first <= 10 else 0.0
        # nDCG@10, binary gains; each gold item can be credited once.
        credited: set[int] = set()
        dcg = 0.0
        for i, r in enumerate(results[:10], start=1):
            for gi, g in enumerate(gold):
                if gi not in credited and matches(r, g, level):
                    credited.add(gi)
                    dcg += 1.0 / math.log2(i + 1)
                    break
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), 10) + 1))
        out[f"{level}_ndcg@10"] = dcg / idcg if idcg else 0.0
    return out


def aggregate(per_question: list[dict]) -> dict:
    def mean(rows: list[dict]) -> dict:
        keys = [k for k in rows[0]["metrics"] if not k.endswith("first_rank")] if rows else []
        return {
            "n": len(rows),
            **{k: round(sum(r["metrics"][k] for r in rows) / len(rows), 4) for k in keys},
        }

    by_kind: dict[str, list[dict]] = defaultdict(list)
    for q in per_question:
        by_kind[q["gold_kind"]].append(q)
    return {
        "overall": mean(per_question),
        "by_kind": {k: mean(v) for k, v in sorted(by_kind.items())},
    }


def run(
    conn,
    embedder,
    settings,
    dataset: Path,
    *,
    modes: list[str],
    no_visual: bool,
    out_root: Path,
    allow_held_out: bool = False,
    search_fn=None,
) -> Path:
    from figurefootnote import retrieval

    search_fn = search_fn or retrieval.search
    items, digest = load_dataset(dataset, allow_held_out=allow_held_out)
    # Unanswerable questions (stage 3, answer eval) have no gold evidence to retrieve.
    skipped = sum(1 for q in items if not q.get("answerable", True))
    items = [q for q in items if q.get("answerable", True)]
    exclude = ["visual"] if no_visual else []
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base = f"{stamp}{'-novisual' if no_visual else ''}"
    out_root.mkdir(parents=True, exist_ok=True)
    n = 1
    out = out_root / base
    while True:
        try:
            out.mkdir(exist_ok=False)
            break
        except FileExistsError:  # two runs in the same second
            n += 1
            out = out_root / f"{base}-{n}"

    scope = retrieval.resolve_scope(conn, None)
    versions = {
        s["key"]: {
            "index_version_id": str(s["index_version_id"]),
            "build_id": str(s["build_id"]),
            "pipeline_fingerprint": s["pipeline_fingerprint"],
            "embedding": f"{s['embedding_model']}@{s['embedding_revision']}",
        }
        for s in scope
    }
    metrics: dict = {
        "dataset": str(dataset),
        "dataset_sha256": digest,
        "questions": len(items),
        "skipped_unanswerable": skipped,
        "splits": dict(sorted(Counter(q.get("split", "dev") for q in items).items())),
        "reviewed_questions": sum(1 for q in items if q.get("reviewed")),
        "no_visual": no_visual,
        "modes": {},
        "index_versions": versions,
        "settings": {
            "retrieval_top_n": settings.retrieval_top_n,
            "rrf_k": settings.rrf_k,
            "fts_config": settings.fts_config,
            "fts_match": settings.fts_match,
            "dense_search": settings.dense_search,
            "hnsw_ef_search": settings.hnsw_ef_search,
            "region_threshold": REGION_THRESHOLD,
        },
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "created_at": stamp,
    }
    per_rows = []
    for mode in modes:
        per_question = []
        t0 = time.monotonic()
        for q in items:
            docs = (q.get("scope") or {}).get("documents")
            res = search_fn(
                conn, embedder, settings, q["question"], documents=docs, mode=mode,
                limit=max(KS), exclude_kinds=exclude, expand=False,
            )  # fmt: skip
            m = score_question(res["results"], q["gold"])
            row = {
                "id": q["id"],
                "mode": mode,
                "question": q["question"],
                "gold_kind": q["gold"][0].get("kind", "text") if q["gold"] else "none",
                "metrics": m,
                "top5": [
                    {k: r[k] for k in ("kind", "document_key", "page_no", "bbox")}
                    for r in res["results"][:5]
                ],
            }
            per_question.append(row)
            per_rows.append(row)
        agg = aggregate(per_question)
        agg["seconds"] = round(time.monotonic() - t0, 2)
        metrics["modes"][mode] = agg

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    with (out / "per_question.jsonl").open("w") as f:
        for row in per_rows:
            f.write(json.dumps(row, default=str) + "\n")
    (out / "report.md").write_text(render_report(metrics, per_rows))
    return out


def render_report(metrics: dict, per_rows: list[dict]) -> str:
    lines = [
        f"# Retrieval eval {metrics['created_at']}",
        "",
        f"- dataset: `{metrics['dataset']}` sha256 `{metrics['dataset_sha256'][:16]}…`, "
        f"{metrics['questions']} questions ({metrics['reviewed_questions']} reviewed)",
        f"- visual representations: {'excluded' if metrics['no_visual'] else 'included'}",
        f"- settings: `{json.dumps(metrics['settings'])}`",
        "",
        "## Overall",
        "",
        "| mode | R@1 page | R@5 page | R@10 page | R@1 region | R@5 region | R@10 region "
        "| R@20 region | MRR@10 region | nDCG@10 region |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode, agg in metrics["modes"].items():
        o = agg["overall"]
        lines.append(
            f"| {mode} | {o['page_recall@1']:.3f} | {o['page_recall@5']:.3f} | "
            f"{o['page_recall@10']:.3f} | {o['region_recall@1']:.3f} | "
            f"{o['region_recall@5']:.3f} | {o['region_recall@10']:.3f} | "
            f"{o['region_recall@20']:.3f} | {o['region_mrr@10']:.3f} | "
            f"{o['region_ndcg@10']:.3f} |"
        )
    lines += ["", "## By gold kind (region level)", ""]
    lines += ["| mode | kind | n | R@1 | R@5 | R@10 | MRR@10 |", "|---|---|---|---|---|---|---|"]
    for mode, agg in metrics["modes"].items():
        for kind, o in agg["by_kind"].items():
            lines.append(
                f"| {mode} | {kind} | {o['n']} | {o['region_recall@1']:.3f} | "
                f"{o['region_recall@5']:.3f} | {o['region_recall@10']:.3f} | "
                f"{o['region_mrr@10']:.3f} |"
            )
    lines += ["", "## Missed at region level within top 10", ""]
    for row in per_rows:
        if row["metrics"]["region_recall@10"] == 0.0:
            top = ", ".join(f"{t['kind']} p{t['page_no']}" for t in row["top5"][:3])
            lines.append(f"- [{row['mode']}] {row['id']} ({row['gold_kind']}): {row['question']} "
                         f"— top: {top or 'nothing'}")  # fmt: skip
    lines += [
        "",
        "## Index versions",
        "",
        "```json",
        json.dumps(metrics["index_versions"], indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)
