"""Figure enrichment for one build: classification (local) and description (provider).

    for each picture element with a crop:
      classification ─ cache (crop sha256 + model + revision) ─► classifier
      description    ─ cache (crop sha256 + model + prompt + context fingerprint)
                       ─ filter (size, class) ─ policy ─ capability ─► describer
                       (bounded concurrency, per-run call budget, printed-value check)

The description context is the caption, nearest heading and printed text sent with the
crop. A new context is a cache miss, so a fixed caption link reaches the description. When
no new call can be made (budget, policy, capability, failure), the newest ok description
of the same image, model and prompt is attached as `ok_stale_context`, so a burst of
context changes never removes descriptions.

Results are cached in `annotation_results` (build-independent) and attached to elements
through `element_annotations` (per build). A failure or skip never fails the build; it
is recorded with its reason. Only the main thread touches the database connection.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from figurefootnote import progress
from figurefootnote.enrich.classifier import FigureClassifier
from figurefootnote.enrich.describer import (
    CallBudget,
    DescriberError,
    FigureContext,
    VisionDescriber,
    strip_nul,
)
from figurefootnote.enrich.provenance import verify_chart
from figurefootnote.providers import policy
from figurefootnote.providers.base import add_usage
from figurefootnote.storage import ObjectStore

log = logging.getLogger(__name__)


@dataclass
class EnrichStats:
    pictures: int = 0
    classification: dict[str, int] = field(default_factory=dict)
    description: dict[str, int] = field(default_factory=dict)
    cache_hits: dict[str, int] = field(default_factory=dict)
    model_calls: int = 0
    usage: dict[str, int] = field(default_factory=dict)
    cost_estimate: float | None = None
    latency_ms: list[int] = field(default_factory=list)
    printed_values: dict[str, int] = field(default_factory=dict)
    context_changed: int = 0  # cache misses where only the context differs from an ok result
    stale_fallback: int = 0  # of those, kept the previous description (ok_stale_context)
    context_changes: list[dict] = field(default_factory=list)  # one entry per such figure
    seconds: float = 0.0

    def count(self, task: str, status: str) -> None:
        d = getattr(self, task)
        d[status] = d.get(status, 0) + 1

    def as_dict(self) -> dict:
        lat = sorted(self.latency_ms)
        return {
            "pictures": self.pictures,
            "classification": self.classification,
            "description": self.description,
            "cache_hits": self.cache_hits,
            "model_calls": self.model_calls,
            "usage": self.usage,
            "cost_estimate": self.cost_estimate,
            "latency_ms": {
                "n": len(lat),
                "median": lat[len(lat) // 2] if lat else None,
                "max": lat[-1] if lat else None,
            },
            "printed_values": self.printed_values,
            "context_changed": self.context_changed,
            "stale_fallback": self.stale_fallback,
            "context_changes": self.context_changes,
            "seconds": round(self.seconds, 2),
        }


# -- SQL ------------------------------------------------------------------------------------


def _pictures(
    conn: psycopg.Connection, build_id: UUID | None = None, element_id: UUID | None = None
) -> list[dict]:
    """Picture elements of a build (or one picture), with what the describer is shown."""
    where, arg = ("e.build_id = %s", build_id) if element_id is None else ("e.id = %s", element_id)
    return conn.execute(
        "SELECT e.id, e.seq, e.page_id, p.page_no, e.payload, e.crop_status,"
        "  e.bbox_l, e.bbox_t, e.bbox_r, e.bbox_b, a.object_key, a.sha256,"
        "  (SELECT string_agg(c.text, ' ' ORDER BY c.seq) FROM element_links l"
        "     JOIN elements c ON c.id = l.to_element_id"
        "    WHERE l.from_element_id = e.id AND l.relation = 'caption') AS caption,"
        "  (SELECT h.text FROM elements h WHERE h.build_id = e.build_id"
        "     AND h.kind IN ('heading', 'title') AND h.seq < e.seq"
        "    ORDER BY h.seq DESC LIMIT 1) AS heading,"
        "  (SELECT array_agg(o.text ORDER BY o.seq) FROM elements o"
        "    WHERE o.page_id = e.page_id AND o.id <> e.id AND o.text <> ''"
        "      AND o.kind NOT IN ('table', 'picture', 'page_text')"
        "      AND (o.bbox_l + o.bbox_r) / 2 BETWEEN e.bbox_l AND e.bbox_r"
        "      AND (o.bbox_t + o.bbox_b) / 2 BETWEEN e.bbox_t AND e.bbox_b) AS inside_texts"
        " FROM elements e JOIN pages p ON p.id = e.page_id"
        " LEFT JOIN artifacts a ON a.id = e.crop_artifact_id"
        f" WHERE {where} AND e.kind = 'picture' ORDER BY e.seq",
        (arg,),
    ).fetchall()


def figure_context(pic: dict) -> tuple[FigureContext, list[str]]:
    """The prompt context for a picture row of `_pictures`, and the raw printed texts
    (used to verify `printed` chart values)."""
    printed = [t["text"] for t in (pic["payload"] or {}).get("child_texts", [])]
    printed += list(pic["inside_texts"] or [])
    ctx = FigureContext(
        page_no=pic["page_no"],
        caption=" ".join((pic["caption"] or "").split()),
        printed_text=[" ".join(t.split()) for t in printed][:200],
        heading=" ".join((pic["heading"] or "").split()),
    )
    return ctx, printed


def context_diff(old: dict | None, new: FigureContext) -> str:
    """Human-readable summary of what changed between a stored context and a new one."""
    if old is None:
        return "context unknown (result predates context keying)"

    def flat(v) -> str:
        return " | ".join(v) if isinstance(v, list) else (v or "")

    def window(v: str, start: int) -> str:
        """Up to 40 characters from just before the first difference."""
        lead = max(0, start - 10)
        out = v[lead : lead + 40]
        return repr(("…" if lead else "") + out + ("…" if lead + 40 < len(v) else ""))

    changes = []
    for k, v in new.fingerprinted().items():
        a, b = flat(old.get(k)), flat(v)
        if old.get(k) == v:
            continue
        i = next(
            (n for n, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
        )
        changes.append(f"{k.replace('_', ' ')}: {window(a, i)} → {window(b, i)}")
    return "; ".join(changes) or "no difference in the stored context"


_KEY = (
    "input_sha256 = %s AND task = %s AND provider = %s AND model = %s"
    " AND model_revision = %s AND prompt_version = %s"
)


def _key_args(sha: str, task: str, who) -> tuple:
    prompt = getattr(who, "prompt_version", "")
    return (sha, task, who.provider, who.model, who.model_revision, prompt)


def _cached(conn, sha: str, task: str, who, context_sha256: str = "") -> dict | None:
    return conn.execute(
        f"SELECT * FROM annotation_results WHERE {_KEY} AND context_sha256 = %s AND status = 'ok'",
        (*_key_args(sha, task, who), context_sha256),
    ).fetchone()


def _previous_ok(conn, sha: str, who) -> dict | None:
    """Newest ok description of the same image, model and prompt, under any context."""
    return conn.execute(
        f"SELECT id, context FROM annotation_results WHERE {_KEY} AND status = 'ok'"
        " ORDER BY created_at DESC, id LIMIT 1",
        _key_args(sha, "description", who),
    ).fetchone()


def _store_result(conn, sha: str, task: str, who, status: str,
                  context: FigureContext | None = None, **kw) -> UUID:  # fmt: skip
    """Insert a result, or replace a cached *failed* one. Returns the row id. Descriptions
    pass their context; classification is image-only."""
    csha = context.fingerprint() if context else ""
    row = conn.execute(
        "INSERT INTO annotation_results (input_sha256, task, provider, model, model_revision,"
        " prompt_version, context_sha256, context, status, output, error, latency_ms, usage,"
        " cost_estimate)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
        " ON CONFLICT ON CONSTRAINT annotation_results_cache_key"
        " DO UPDATE SET status = EXCLUDED.status, output = EXCLUDED.output,"
        "   error = EXCLUDED.error, latency_ms = EXCLUDED.latency_ms, usage = EXCLUDED.usage,"
        "   cost_estimate = EXCLUDED.cost_estimate, context = EXCLUDED.context,"
        "   created_at = now()"
        "   WHERE annotation_results.status = 'failed'"
        " RETURNING id",
        (
            *_key_args(sha, task, who),
            csha,
            Jsonb(strip_nul(context.as_record())) if context else None,
            status,
            Jsonb(strip_nul(kw.get("output") or {})),
            strip_nul(kw.get("error")),
            kw.get("latency_ms"),
            Jsonb(strip_nul(kw["usage"])) if kw.get("usage") is not None else None,
            kw.get("cost_estimate"),
        ),
    ).fetchone()
    if row is not None:
        return row["id"]
    return conn.execute(  # an ok row already exists (another run won the race)
        f"SELECT id FROM annotation_results WHERE {_KEY} AND context_sha256 = %s",
        (*_key_args(sha, task, who), csha),
    ).fetchone()["id"]


def _attach(conn, stats, build_id, element_id, task, status, result_id=None, detail=None,
            hit=False) -> bool:  # fmt: skip
    """Link an element to a result (or record why there is none) and count it.

    A usable link is never downgraded: `ok` and `ok_stale_context` are never replaced by a
    skip or a failure, and `ok` never becomes `ok_stale_context`. A re-run that hits the
    budget cap, runs in local-only mode, or fails, keeps the description it had; a fresh
    `ok` replaces a stale one."""
    row = conn.execute(
        "INSERT INTO element_annotations (build_id, element_id, task, result_id, status,"
        " detail, cache_hit) VALUES (%s, %s, %s, %s, %s, %s, %s)"
        " ON CONFLICT (element_id, task) DO UPDATE SET result_id = EXCLUDED.result_id,"
        "  status = EXCLUDED.status, detail = EXCLUDED.detail, cache_hit = EXCLUDED.cache_hit,"
        "  created_at = now()"
        "  WHERE element_annotations.status NOT IN ('ok', 'ok_stale_context')"
        "     OR EXCLUDED.status = 'ok'"
        "     OR (element_annotations.status = 'ok_stale_context'"
        "         AND EXCLUDED.status = 'ok_stale_context')"
        " RETURNING 1",
        (build_id, element_id, task, result_id, status, strip_nul(detail), hit),
    ).fetchone()
    if row is None:
        kept = conn.execute(
            "SELECT status FROM element_annotations WHERE element_id = %s AND task = %s",
            (element_id, task),
        ).fetchone()["status"]
        stats.count(task, f"kept_{kept} ({status})")
    else:
        stats.count(task, status)
    return row is not None


def _skip_description(conn, stats, build_id, pic, ctx, prev, status, detail) -> None:
    """Record why no fresh description was made, falling back to `prev` (the newest ok
    description of the same image, model and prompt) when there is one."""
    if prev is None:
        _attach(conn, stats, build_id, pic["id"], "description", status, detail=detail)
        return
    change = context_diff(prev["context"], ctx)
    why = f"{status}: {detail}; previous description kept; context changed: {change}"
    if _attach(conn, stats, build_id, pic["id"], "description", "ok_stale_context",
               prev["id"], why[:1000], hit=True):  # fmt: skip
        stats.stale_fallback += 1
        _note_change(stats, pic, change, "kept_previous")


def _note_change(stats, pic, change: str, outcome: str) -> None:
    stats.context_changes.append(
        {
            "element_id": str(pic["id"]),
            "page_no": pic["page_no"],
            "change": change,
            "outcome": outcome,
        }
    )


def load_annotations(conn: psycopg.Connection, build_id: UUID) -> dict[UUID, dict]:
    """element_id -> {task: output, f"{task}_model": model} for usable annotations;
    f"{task}_stale": True marks an `ok_stale_context` description."""
    out: dict[UUID, dict] = {}
    for r in conn.execute(
        "SELECT ea.element_id, ea.task, ea.status, r.output, r.model FROM element_annotations ea"
        " JOIN annotation_results r ON r.id = ea.result_id"
        " WHERE ea.build_id = %s AND ea.status IN ('ok', 'ok_stale_context')"
        " AND r.status = 'ok'",
        (build_id,),
    ):
        d = out.setdefault(r["element_id"], {})
        d[r["task"]] = r["output"]
        d[f"{r['task']}_model"] = r["model"]
        if r["status"] == "ok_stale_context":
            d[f"{r['task']}_stale"] = True
    return out


# -- main -----------------------------------------------------------------------------------


def _policy_skip(settings, describer: VisionDescriber | None) -> tuple[str, str] | None:
    if describer is None:
        return "skipped_policy", "no FF_VLM_PROVIDER configured"
    why = policy.blocked(settings, describer)
    if why:
        return "skipped_policy", why
    if not describer.supports_images:
        return "skipped_capability", f"{describer.model} cannot take images"
    return None


def enrich_build(
    conn: psycopg.Connection,
    store: ObjectStore,
    build_id: UUID,
    *,
    settings,
    classifier: FigureClassifier | None,
    describer: VisionDescriber | None,
    budget: CallBudget | None = None,
    only_missing: bool = False,
) -> EnrichStats:
    """Enrich every picture of a build. With only_missing, elements that already have an
    `ok` annotation for a task keep it (used by `figurefootnote enrich` without --rebuild)."""
    t0 = time.monotonic()
    budget = budget or CallBudget(settings.vlm_max_calls_per_run, settings.vlm_max_cost_per_run)
    stats = EnrichStats()
    done: set[tuple[UUID, str]] = set()
    if only_missing:
        done = {
            (r["element_id"], r["task"])
            for r in conn.execute(
                "SELECT element_id, task FROM element_annotations"
                " WHERE build_id = %s AND status = 'ok'",
                (build_id,),
            )
        }
    if settings.vlm_max_cost_per_run is not None and None in (
        settings.vlm_price_input_per_mtok,
        settings.vlm_price_output_per_mtok,
    ):
        log.warning("FF_VLM_MAX_COST_PER_RUN is set but prices are not: the cost cap cannot trip")
    existing = load_annotations(conn, build_id) if only_missing else {}
    policy = _policy_skip(settings, describer)
    queue: list[tuple[dict, bytes, FigureContext, list[str], dict | None]] = []

    pictures = _pictures(conn, build_id)
    for i, pic in enumerate(pictures):
        progress.report("figures", i, len(pictures))
        stats.pictures += 1
        eid = pic["id"]
        if pic["crop_status"] != "cropped" or not pic["object_key"]:
            for task in ("classification", "description"):
                if (eid, task) not in done:
                    _attach(conn, stats, build_id, eid, task, "skipped_filter", detail="no crop")
            continue
        png: bytes | None = None
        label = None

        # classification ------------------------------------------------------------------
        if (eid, "classification") in done:
            label = (existing.get(eid, {}).get("classification") or {}).get("label")
            stats.count("classification", "already_ok")
        elif classifier is None:
            _attach(
                conn,
                stats,
                build_id,
                eid,
                "classification",
                "skipped_policy",
                detail="no classifier",
            )
        else:
            hit = _cached(conn, pic["sha256"], "classification", classifier)
            if hit:
                _attach(conn, stats, build_id, eid, "classification", "ok", hit["id"], hit=True)
                stats.cache_hits["classification"] = stats.cache_hits.get("classification", 0) + 1
                label = hit["output"].get("label")
            else:
                png = store.get(pic["object_key"])
                t = time.monotonic()
                try:
                    out = classifier.classify(png)
                    rid = _store_result(
                        conn,
                        pic["sha256"],
                        "classification",
                        classifier,
                        "ok",
                        output=out,
                        latency_ms=int((time.monotonic() - t) * 1000),
                    )
                    _attach(conn, stats, build_id, eid, "classification", "ok", rid)
                    label = out.get("label")
                except Exception as e:
                    log.exception("classification failed for %s", eid)
                    rid = _store_result(
                        conn, pic["sha256"], "classification", classifier, "failed", error=str(e)
                    )
                    _attach(
                        conn, stats, build_id, eid, "classification", "failed", rid, str(e)[:500]
                    )

        # description ---------------------------------------------------------------------
        if (eid, "description") in done:
            stats.count("description", "already_ok")
            continue
        ctx, printed = figure_context(pic)
        # A cached result needs no outbound call, so it is served before policy and budget.
        hit = (
            _cached(conn, pic["sha256"], "description", describer, ctx.fingerprint())
            if describer
            else None
        )
        if hit:
            _attach(conn, stats, build_id, eid, "description", "ok", hit["id"], hit=True)
            stats.cache_hits["description"] = stats.cache_hits.get("description", 0) + 1
            continue
        area = (pic["bbox_r"] - pic["bbox_l"]) * (pic["bbox_b"] - pic["bbox_t"])
        if area < settings.vlm_min_area_pt2 or (label and label in settings.vlm_skip_classes):
            why = f"class {label}" if label in settings.vlm_skip_classes else f"area {area:.0f} pt²"
            _attach(conn, stats, build_id, eid, "description", "skipped_filter", detail=why)
            continue
        # Same image, model and prompt described before under another context?
        prev = _previous_ok(conn, pic["sha256"], describer) if describer else None
        if prev is not None:
            stats.context_changed += 1
        if policy is not None:
            _skip_description(conn, stats, build_id, pic, ctx, prev, policy[0], policy[1])
            continue
        queue.append((pic, png or store.get(pic["object_key"]), ctx, printed, prev))

    # Hosted calls run concurrently; results are written here, on the main thread.
    if queue:
        progress.report("describe", 0, len(queue))
        workers = max(1, settings.vlm_max_concurrency)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(describer.describe, png, ctx, budget): (pic, ctx, printed, prev)
                for pic, png, ctx, printed, prev in queue
            }
            try:
                for n_done, fut in enumerate(as_completed(futures), 1):
                    progress.report("describe", n_done, len(queue))
                    pic, ctx, printed, prev = futures[fut]
                    eid, sha = pic["id"], pic["sha256"]
                    try:
                        res = fut.result()
                    except DescriberError as e:
                        stats.model_calls += e.attempts
                        add_usage(stats.usage, e.usage)
                        if e.kind in ("budget", "capability"):
                            status = f"skipped_{e.kind}"
                        else:
                            status = "failed"
                            if e.kind == "invalid_output":  # a real model answer: keep it visible
                                rid = _store_result(
                                    conn, sha, "description", describer, "failed", ctx,
                                    error=str(e), usage=e.usage,
                                )  # fmt: skip
                                if prev is None:
                                    _attach(conn, stats, build_id, eid, "description",
                                            "failed", rid, str(e)[:500])  # fmt: skip
                                    continue
                        _skip_description(
                            conn, stats, build_id, pic, ctx, prev, status, str(e)[:500]
                        )
                        continue
                    except Exception as e:  # a describer bug must not fail the build
                        log.exception("describer crashed on %s", eid)
                        _skip_description(
                            conn, stats, build_id, pic, ctx, prev, "failed", repr(e)[:500]
                        )
                        continue
                    out, prov = verify_chart(res.output, printed)
                    for k, v in prov.items():
                        stats.printed_values[k] = stats.printed_values.get(k, 0) + v
                    stats.model_calls += res.attempts
                    stats.latency_ms.append(res.latency_ms)
                    add_usage(stats.usage, res.usage)
                    if res.cost_estimate is not None:
                        stats.cost_estimate = (stats.cost_estimate or 0.0) + res.cost_estimate
                    try:
                        rid = _store_result(
                            conn,
                            sha,
                            "description",
                            describer,
                            "ok",
                            ctx,
                            output=out,
                            latency_ms=res.latency_ms,
                            usage=res.usage,
                            cost_estimate=res.cost_estimate,
                        )
                    except psycopg.DataError as e:  # one odd model answer must not fail the build
                        log.exception("could not store description for %s", eid)
                        why = f"{type(e).__name__}: {e}"[:500]
                        _skip_description(conn, stats, build_id, pic, ctx, prev, "failed", why)
                        continue
                    _attach(conn, stats, build_id, eid, "description", "ok", rid)
                    if prev is not None:
                        _note_change(stats, pic, context_diff(prev["context"], ctx), "redescribed")
            except BaseException:
                # Don't pay for queued calls whose results would be thrown away.
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    stats.seconds = time.monotonic() - t0
    return stats


# -- one-off backfill (decision B) ----------------------------------------------------------


def backfill_context(conn: psycopg.Connection) -> dict:
    """Give description results made before context keying their context, for free.

    For each result without a stored context, the context is rebuilt from an element linked
    to it, preferring an element of an active build (the producing build may since have
    been garbage-collected). Results with no linked element keep context_sha256 = '' and
    serve only as stale fallbacks. Idempotent: results that have a context are skipped.
    Only `ok` links count (a stale link belongs to a newer context). A result whose new
    key already exists (an enrich ran first) is left as a fallback and reported as
    superseded. Run it before `builds reap --gc`, which deletes failed builds' links."""
    report = {"results": 0, "backfilled": 0, "unlinked": [], "contexts_disagree": [],
              "superseded": []}  # fmt: skip
    with conn.transaction():
        _backfill(conn, report)
    return report


def _backfill(conn: psycopg.Connection, report: dict) -> None:
    rows = conn.execute(
        "SELECT id FROM annotation_results WHERE task = 'description' AND context IS NULL"
        " ORDER BY created_at, id FOR UPDATE"
    ).fetchall()
    for r in rows:
        report["results"] += 1
        links = conn.execute(
            "SELECT ea.element_id, (ab.build_id IS NOT NULL) AS active"
            " FROM element_annotations ea"
            " LEFT JOIN active_builds ab ON ab.build_id = ea.build_id"
            " WHERE ea.result_id = %s AND ea.task = 'description' AND ea.status = 'ok'"
            " ORDER BY active DESC, ea.created_at DESC, ea.element_id",
            (r["id"],),
        ).fetchall()
        contexts = []
        for link in links:
            pics = _pictures(conn, element_id=link["element_id"])
            if pics:
                contexts.append(figure_context(pics[0])[0])
        if not contexts:
            report["unlinked"].append(str(r["id"]))
            continue
        ctx = contexts[0]
        if any(c.fingerprint() != ctx.fingerprint() for c in contexts[1:]):
            report["contexts_disagree"].append(str(r["id"]))
        # An enrich run after the migration may already have stored a result for this
        # image, model, prompt and context; then this older one stays a fallback only.
        clash = conn.execute(
            "SELECT 1 FROM annotation_results a JOIN annotation_results o"
            "  ON (a.input_sha256, a.task, a.provider, a.model, a.model_revision,"
            "      a.prompt_version) = (o.input_sha256, o.task, o.provider, o.model,"
            "      o.model_revision, o.prompt_version)"
            " WHERE o.id = %s AND a.id <> o.id AND a.context_sha256 = %s",
            (r["id"], ctx.fingerprint()),
        ).fetchone()
        if clash:
            report["superseded"].append(str(r["id"]))
            continue
        conn.execute(
            "UPDATE annotation_results SET context_sha256 = %s, context = %s WHERE id = %s",
            (ctx.fingerprint(), Jsonb(strip_nul(ctx.as_record())), r["id"]),
        )
        report["backfilled"] += 1
