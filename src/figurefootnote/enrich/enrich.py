"""Figure enrichment for one build: classification (local) and description (provider).

    for each picture element with a crop:
      classification ─ cache (crop sha256 + model + revision) ─► classifier
      description    ─ policy ─ capability ─ filter (size, class) ─ cache ─► describer
                       (bounded concurrency, per-run call budget, printed-value check)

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

from figurefootnote.enrich.classifier import FigureClassifier
from figurefootnote.enrich.describer import (
    CallBudget,
    DescriberError,
    FigureContext,
    VisionDescriber,
    strip_nul,
)
from figurefootnote.enrich.provenance import verify_chart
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
            "seconds": round(self.seconds, 2),
        }


# -- SQL ------------------------------------------------------------------------------------


def _pictures(conn: psycopg.Connection, build_id: UUID) -> list[dict]:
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
        " WHERE e.build_id = %s AND e.kind = 'picture' ORDER BY e.seq",
        (build_id,),
    ).fetchall()


def _cached(conn, sha: str, task: str, who) -> dict | None:
    return conn.execute(
        "SELECT * FROM annotation_results WHERE input_sha256 = %s AND task = %s"
        " AND provider = %s AND model = %s AND model_revision = %s AND prompt_version = %s"
        " AND status = 'ok'",
        (
            sha,
            task,
            who.provider,
            who.model,
            who.model_revision,
            getattr(who, "prompt_version", ""),
        ),
    ).fetchone()


def _store_result(conn, sha: str, task: str, who, status: str, **kw) -> UUID:
    """Insert a result, or replace a cached *failed* one. Returns the row id."""
    prompt = getattr(who, "prompt_version", "")
    row = conn.execute(
        "INSERT INTO annotation_results (input_sha256, task, provider, model, model_revision,"
        " prompt_version, status, output, error, latency_ms, usage, cost_estimate)"
        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
        " ON CONFLICT (input_sha256, task, provider, model, model_revision, prompt_version)"
        " DO UPDATE SET status = EXCLUDED.status, output = EXCLUDED.output,"
        "   error = EXCLUDED.error, latency_ms = EXCLUDED.latency_ms, usage = EXCLUDED.usage,"
        "   cost_estimate = EXCLUDED.cost_estimate, created_at = now()"
        "   WHERE annotation_results.status = 'failed'"
        " RETURNING id",
        (
            sha,
            task,
            who.provider,
            who.model,
            who.model_revision,
            prompt,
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
        "SELECT id FROM annotation_results WHERE input_sha256 = %s AND task = %s"
        " AND provider = %s AND model = %s AND model_revision = %s AND prompt_version = %s",
        (sha, task, who.provider, who.model, who.model_revision, prompt),
    ).fetchone()["id"]


def _attach(conn, stats, build_id, element_id, task, status, result_id=None, detail=None,
            hit=False) -> bool:  # fmt: skip
    """Link an element to a result (or record why there is none) and count it.

    An existing `ok` link is never downgraded to a skip or a failure: a re-run that hits
    the budget cap, runs in local-only mode, or fails, keeps the description it had."""
    row = conn.execute(
        "INSERT INTO element_annotations (build_id, element_id, task, result_id, status,"
        " detail, cache_hit) VALUES (%s, %s, %s, %s, %s, %s, %s)"
        " ON CONFLICT (element_id, task) DO UPDATE SET result_id = EXCLUDED.result_id,"
        "  status = EXCLUDED.status, detail = EXCLUDED.detail, cache_hit = EXCLUDED.cache_hit,"
        "  created_at = now()"
        "  WHERE element_annotations.status <> 'ok' OR EXCLUDED.status = 'ok'"
        " RETURNING 1",
        (build_id, element_id, task, result_id, status, strip_nul(detail), hit),
    ).fetchone()
    stats.count(task, status if row else f"kept_ok ({status})")
    return row is not None


def load_annotations(conn: psycopg.Connection, build_id: UUID) -> dict[UUID, dict]:
    """element_id -> {task: output, f"{task}_model": model} for ok annotations."""
    out: dict[UUID, dict] = {}
    for r in conn.execute(
        "SELECT ea.element_id, ea.task, r.output, r.model FROM element_annotations ea"
        " JOIN annotation_results r ON r.id = ea.result_id"
        " WHERE ea.build_id = %s AND ea.status = 'ok' AND r.status = 'ok'",
        (build_id,),
    ):
        d = out.setdefault(r["element_id"], {})
        d[r["task"]] = r["output"]
        d[f"{r['task']}_model"] = r["model"]
    return out


# -- main -----------------------------------------------------------------------------------


def _policy_skip(settings, describer: VisionDescriber | None) -> tuple[str, str] | None:
    if describer is None:
        return "skipped_policy", "no FF_VLM_PROVIDER configured"
    if describer.hosted and settings.key_for(describer.provider) is None:
        why = "FF_LOCAL_ONLY=true" if settings.local_only else f"no key for {describer.provider}"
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
    queue: list[tuple[dict, bytes, FigureContext, list[str]]] = []

    for pic in _pictures(conn, build_id):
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
        # A cached result needs no outbound call, so it is served before policy and budget.
        hit = _cached(conn, pic["sha256"], "description", describer) if describer else None
        if hit:
            _attach(conn, stats, build_id, eid, "description", "ok", hit["id"], hit=True)
            stats.cache_hits["description"] = stats.cache_hits.get("description", 0) + 1
            continue
        if policy is not None:
            _attach(conn, stats, build_id, eid, "description", policy[0], detail=policy[1])
            continue
        area = (pic["bbox_r"] - pic["bbox_l"]) * (pic["bbox_b"] - pic["bbox_t"])
        if area < settings.vlm_min_area_pt2 or (label and label in settings.vlm_skip_classes):
            why = f"class {label}" if label in settings.vlm_skip_classes else f"area {area:.0f} pt²"
            _attach(conn, stats, build_id, eid, "description", "skipped_filter", detail=why)
            continue
        printed = [t["text"] for t in (pic["payload"] or {}).get("child_texts", [])]
        printed += list(pic["inside_texts"] or [])
        ctx = FigureContext(
            page_no=pic["page_no"],
            caption=" ".join((pic["caption"] or "").split()),
            printed_text=[" ".join(t.split()) for t in printed][:200],
            heading=" ".join((pic["heading"] or "").split()),
        )
        queue.append((pic, png or store.get(pic["object_key"]), ctx, printed))

    # Hosted calls run concurrently; results are written here, on the main thread.
    if queue:
        workers = max(1, settings.vlm_max_concurrency)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(describer.describe, png, ctx, budget): (pic, printed)
                for pic, png, ctx, printed in queue
            }
            try:
                for fut in as_completed(futures):
                    pic, printed = futures[fut]
                    eid, sha = pic["id"], pic["sha256"]
                    try:
                        res = fut.result()
                    except DescriberError as e:
                        stats.model_calls += e.attempts
                        _add_usage(stats, e.usage)
                        if e.kind == "budget":
                            _attach(
                                conn,
                                stats,
                                build_id,
                                eid,
                                "description",
                                "skipped_budget",
                                detail=str(e),
                            )
                        elif e.kind == "capability":
                            _attach(
                                conn,
                                stats,
                                build_id,
                                eid,
                                "description",
                                "skipped_capability",
                                detail=str(e),
                            )
                        else:
                            rid = None
                            if e.kind == "invalid_output":  # a real model answer: keep it visible
                                rid = _store_result(
                                    conn, sha, "description", describer, "failed",
                                    error=str(e), usage=e.usage,
                                )  # fmt: skip
                            _attach(
                                conn,
                                stats,
                                build_id,
                                eid,
                                "description",
                                "failed",
                                rid,
                                str(e)[:500],
                            )
                        continue
                    except Exception as e:  # a describer bug must not fail the build
                        log.exception("describer crashed on %s", eid)
                        _attach(
                            conn,
                            stats,
                            build_id,
                            eid,
                            "description",
                            "failed",
                            detail=repr(e)[:500],
                        )
                        continue
                    out, prov = verify_chart(res.output, printed)
                    for k, v in prov.items():
                        stats.printed_values[k] = stats.printed_values.get(k, 0) + v
                    stats.model_calls += res.attempts
                    stats.latency_ms.append(res.latency_ms)
                    _add_usage(stats, res.usage)
                    if res.cost_estimate is not None:
                        stats.cost_estimate = (stats.cost_estimate or 0.0) + res.cost_estimate
                    try:
                        rid = _store_result(
                            conn,
                            sha,
                            "description",
                            describer,
                            "ok",
                            output=out,
                            latency_ms=res.latency_ms,
                            usage=res.usage,
                            cost_estimate=res.cost_estimate,
                        )
                    except psycopg.DataError as e:  # one odd model answer must not fail the build
                        log.exception("could not store description for %s", eid)
                        why = f"{type(e).__name__}: {e}"[:500]
                        _attach(conn, stats, build_id, eid, "description", "failed", detail=why)
                        continue
                    _attach(conn, stats, build_id, eid, "description", "ok", rid)
            except BaseException:
                # Don't pay for queued calls whose results would be thrown away.
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    stats.seconds = time.monotonic() - t0
    return stats


def _add_usage(stats: EnrichStats, usage: dict) -> None:
    for k, v in (usage or {}).items():
        if isinstance(v, int) and not isinstance(v, bool):
            stats.usage[k] = stats.usage.get(k, 0) + v
