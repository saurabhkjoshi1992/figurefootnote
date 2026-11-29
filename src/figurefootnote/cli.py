"""figurefootnote command line.

figurefootnote migrate
figurefootnote ingest PATH_OR_URL [--document-key K] [--title T] [--rebuild] [--allow-degraded]
figurefootnote builds list [--document K]
figurefootnote builds activate BUILD_ID          # roll back / forward
figurefootnote builds reap [--gc]                # abandoned builds/indexes of dead processes
figurefootnote enrich [--document K] [--rebuild] [--no-reindex]
figurefootnote enrich --backfill-context         # one-off: context for pre-stage-3 results
figurefootnote reindex [--document K | --build ID]
figurefootnote search "question" [--document K ...] [--collection C] [--mode M] [--json]
figurefootnote ask "question" [--document K ...] [--collection C] [--no-images] [--json]
figurefootnote answers show ANSWER_ID [--json]
figurefootnote collections create KEY [--title T] | add KEY DOC... | remove KEY DOC... | list
figurefootnote eval retrieval --dataset eval/dev.jsonl [--mode M ...] [--no-visual]
figurefootnote eval answers --dataset eval/dev.jsonl [--limit N] [--kinds K,..] [--no-images]
figurefootnote doctor [--need api|ingest|all] [--json]
figurefootnote models fetch | verify
figurefootnote cache export DIR | import DIR    # model-output caches (release artifacts)
figurefootnote backup objects --out DIR | restore-objects --from DIR
figurefootnote documents delete KEY [--yes] [--keep-cache]
figurefootnote inspect DOCUMENT_KEY [--page N] [--build ID]
figurefootnote serve [--host H] [--port P]
figurefootnote worker [--once]                 # ingests PDFs uploaded in the browser
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from uuid import UUID

from figurefootnote import db
from figurefootnote.config import get_settings
from figurefootnote.ingest import repository as repo
from figurefootnote.storage import S3ObjectStore, build_prefix


def _store(settings) -> S3ObjectStore:
    store = S3ObjectStore.from_settings(settings)
    store.ensure_bucket()
    return store


def cmd_migrate(args, settings) -> int:
    with db.connect(settings.database_url) as conn:
        applied = db.migrate(conn)
    print("applied:", ", ".join(applied) if applied else "nothing (up to date)")
    return 0


def cmd_ingest(args, settings) -> int:
    from figurefootnote import progress
    from figurefootnote.ingest.fetch import FetchError
    from figurefootnote.ingest.worker import build_ingestor
    from figurefootnote.pdf import PdfError

    store = _store(settings)
    ingestor = build_ingestor(settings, store)  # Docling + torch: loaded lazily
    if not args.quiet:
        print(
            f"ingesting {args.source}: parsing, OCR where needed, figure descriptions and"
            " indexing. Roughly 1 min per 15 born-digital pages, up to ~15 min per 70 scanned"
            " pages on a CPU-only host. Add -v before `ingest` for step-by-step logs.",
            file=sys.stderr,
        )
    seen: set[str] = set()

    def show(phase: str, done: int | None, total: int | None) -> None:
        if phase not in seen:  # one line per phase
            seen.add(phase)
            print(f"  {phase}" + (f" ({total})" if total else ""), file=sys.stderr)

    try:
        with progress.listening(show if not args.quiet else lambda *a: None):
            result = ingestor.ingest(
                args.source,
                document_key=args.document_key,
                title=args.title,
                rebuild=args.rebuild,
                allow_degraded=args.allow_degraded,
            )
    except (FetchError, PdfError) as e:  # bad input; already recorded as 'rejected'
        print(json.dumps({"outcome": "rejected", "message": str(e)}, indent=2))
        return 2
    print(
        json.dumps(
            {
                "outcome": result.outcome,
                "document_key": result.document_key,
                "sha256": result.sha256,
                "version_id": str(result.version_id),
                "build_id": str(result.build_id) if result.build_id else None,
                "build_status": result.build_status,
                "message": result.message,
                "summary": result.summary,
                "validation": result.validation,
            },
            indent=2,
            default=str,
        )
    )
    # 0: new_version, rebuilt, duplicate, ready   2: failed/rejected   3: stale_pipeline
    return {"failed": 2, "stale_pipeline": 3}.get(result.outcome, 0)


def cmd_worker(args, settings) -> int:
    from figurefootnote.ingest import worker

    return worker.run(settings, _store(settings), once=args.once, poll_s=args.poll_s)


def cmd_builds(args, settings) -> int:
    with db.connect(settings.database_url) as conn:
        if args.builds_cmd == "list":
            rows = repo.list_builds(conn, args.document)
            for r in rows:
                flag = "*" if r["is_active"] else " "
                print(
                    f"{flag} {r['id']}  {r['document_key']:<28} {r['status']:<10} "
                    f"sha={r['sha256'][:12]} pages={r['pages']:<4} elements={r['elements']:<5} "
                    f"fp={r['pipeline_fingerprint']} started={r['started_at']:%Y-%m-%d %H:%M:%S}"
                    + (f"  error={r['error'][:80]}" if r["error"] else "")
                )
            return 0
        if args.builds_cmd == "activate":
            try:
                prev = repo.activate(conn, UUID(args.build_id))
            except ValueError as e:
                print(f"refused: {e}", file=sys.stderr)
                return 2
            print(f"active: {args.build_id} with its index (previous: {prev})")
            return 0
        if args.builds_cmd == "reap":
            reaped = repo.reap_abandoned(conn)
            print(f"marked abandoned: {[str(b) for b in reaped]}")
            if args.gc:
                pending = conn.execute(
                    "SELECT count(*) AS n FROM annotation_results"
                    " WHERE task = 'description' AND context IS NULL"
                ).fetchone()["n"]
                if pending:
                    print(
                        f"warning: {pending} description result(s) have no stored context;"
                        " GC may remove the only elements they can be backfilled from"
                        " (run `figurefootnote enrich --backfill-context` first)",
                        file=sys.stderr,
                    )
                for iv in repo.gc_index_versions(conn):
                    print(f"gc index version {iv}: deleted its rows")
                store = _store(settings)
                for row in conn.execute(
                    "SELECT id FROM builds WHERE status IN ('failed', 'abandoned')"
                ).fetchall():
                    # Rows first: if object deletion then fails, only orphan objects under
                    # builds/<id>/ remain; never rows pointing at missing objects.
                    repo.delete_build_rows(conn, row["id"])
                    n = store.delete_prefix(build_prefix(row["id"]))
                    print(f"gc {row['id']}: deleted its rows and {n} objects")
            return 0
    return 1


def _active_builds(conn, document: str | None) -> list[dict]:
    sql = "SELECT d.key, a.build_id FROM active_builds a JOIN documents d ON d.id = a.document_id"
    if document:
        return conn.execute(sql + " WHERE d.key = %s", (document,)).fetchall()
    return conn.execute(sql + " ORDER BY d.key").fetchall()


def _index_and_activate(conn, indexer, build_id: UUID) -> dict:
    res = indexer.index(conn, build_id)
    out = {
        "index_version_id": str(res.index_version_id),
        "ok": res.ok,
        "stats": res.stats,
        "errors": res.validation.get("errors"),
    }
    if res.ok:
        active = conn.execute(
            "SELECT 1 FROM active_builds WHERE build_id = %s", (build_id,)
        ).fetchone()
        out["activation"] = (
            repo.activate_index(conn, res.index_version_id)
            if active
            else {"activated": False, "reason": "build is not active; index left ready"}
        )
    return out


def cmd_reindex(args, settings) -> int:
    from figurefootnote.index.service import BuildIndexer

    indexer = BuildIndexer.from_settings(settings, _store(settings))
    report = {}
    with db.connect(settings.database_url) as conn:
        if args.build:
            targets = [{"key": None, "build_id": UUID(args.build)}]
        else:
            targets = _active_builds(conn, args.document)
        if not targets:
            print("nothing to index", file=sys.stderr)
            return 1
        for t in targets:
            report[t["key"] or str(t["build_id"])] = _index_and_activate(
                conn, indexer, t["build_id"]
            )
    print(json.dumps(report, indent=2, default=str))
    return 0 if all(r["ok"] for r in report.values()) else 2


def cmd_enrich(args, settings) -> int:
    from figurefootnote.enrich.describer import CallBudget
    from figurefootnote.index.service import BuildIndexer

    if args.backfill_context:
        from figurefootnote.enrich.enrich import backfill_context

        with db.connect(settings.database_url) as conn:
            report = backfill_context(conn)
        print(json.dumps(report, indent=2))
        if report["unlinked"]:
            print(
                f"warning: {len(report['unlinked'])} description result(s) have no linked"
                " element; they keep an empty context and serve only as stale fallbacks",
                file=sys.stderr,
            )
        return 0

    indexer = BuildIndexer.from_settings(settings, _store(settings))
    budget = CallBudget(settings.vlm_max_calls_per_run, settings.vlm_max_cost_per_run)
    report = {}
    with db.connect(settings.database_url) as conn:
        pending = conn.execute(
            "SELECT count(*) AS n FROM annotation_results"
            " WHERE task = 'description' AND context IS NULL"
        ).fetchone()["n"]
        if pending:
            print(
                f"warning: {pending} description result(s) predate context keying; without"
                " `figurefootnote enrich --backfill-context` first, their figures are"
                " described again (paid calls)",
                file=sys.stderr,
            )
        targets = _active_builds(conn, args.document)
        if not targets:
            print("nothing to enrich", file=sys.stderr)
            return 1
        for t in targets:
            stats = indexer.enrich(
                conn, t["build_id"], budget=budget, only_missing=not args.rebuild
            )
            entry = {"build_id": str(t["build_id"]), "enrichment": stats}
            if not args.no_reindex:
                entry["index"] = _index_and_activate(conn, indexer, t["build_id"])
            report[t["key"]] = entry
    report["_run"] = {"model_calls": budget.calls, "cap": budget.max_calls}
    print(json.dumps(report, indent=2, default=str))
    failed = [
        k
        for k, v in report.items()
        if isinstance(v, dict) and v.get("index", {}).get("ok") is False
    ]
    return 2 if failed else 0


def cmd_collections(args, settings) -> int:
    from figurefootnote import collections_repo as coll

    with db.connect(settings.database_url) as conn:
        try:
            if args.coll_cmd == "create":
                made = coll.create(conn, args.key, args.title)
                print(f"created {args.key}" if made else f"{args.key} already exists")
            elif args.coll_cmd == "add":
                print(f"added {coll.add(conn, args.key, args.documents)} to {args.key}")
            elif args.coll_cmd == "remove":
                print(f"removed {coll.remove(conn, args.key, args.documents)} from {args.key}")
            else:
                for c in coll.list_all(conn):
                    title = f" ({c['title']})" if c["title"] else ""
                    print(f"{c['key']}{title}: {', '.join(c['documents']) or '(empty)'}")
        except (coll.UnknownScope, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    return 0


def _print_answer(a: dict) -> None:
    print(f"status: {a['status']}" + ("  (cached)" if a.get("cache_hit") else ""))
    if a["answer_text"]:
        print()
        print(a["answer_text"])
    v = a["validation"] or {}
    if a["status"] == "citation_failed":
        print("\nUNVERIFIED: citation errors remain after repair:")
        for e in v.get("hard_errors", []):
            print(f"  - {e}")
    for w in v.get("warnings", []):
        print(f"warning: {w}")
    if (a["output"] or {}).get("missing"):
        print(f"missing: {a['output']['missing']}")
    if a["error"] and a["status"] not in ("citation_failed",):
        print(f"error: {a['error']}")
    ev = {e["id"]: e for e in a["evidence"]}
    if a["citations"]:
        print("\ncitations:")
    seen = set()
    for c in a["citations"]:
        if c["marker"] in seen:
            continue
        seen.add(c["marker"])
        e = ev[c["marker"]]
        marks = []
        if c["quote_verified"] is not None:
            marks.append("quote verified" if c["quote_verified"] else "quote NOT found")
        if c["numbers_supported"] is False:
            marks.append("numbers not found")
        if c["derived"]:
            marks.append("derived")
        extra = f"  [{', '.join(marks)}]" if marks else ""
        print(f"  [{c['marker']}] {c['kind']} {c['document_key']} p{c['page_no']}{extra}")
        print(f"       {e['region_url']}")
    print(
        f"\nmodel: {a['provider']}/{a['model']} ({a['prompt_version']})"
        f"  answer: /answers/{a['id']}  attempts: {a['attempts']}  {a['latency_ms']} ms"
    )


def cmd_ask(args, settings) -> int:
    from figurefootnote.answer.providers import answer_provider_from_settings
    from figurefootnote.answer.service import ask
    from figurefootnote.collections_repo import UnknownScope
    from figurefootnote.index.embedding import BgeEmbedder

    try:
        provider = answer_provider_from_settings(settings)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    embedder = BgeEmbedder.from_settings(settings)
    with db.connect(settings.database_url) as conn:
        try:
            a = ask(conn, _store(settings), embedder, settings, provider, args.question,
                    documents=args.document or None, collection=args.collection,
                    images=not args.no_images, source="cli")  # fmt: skip
        except UnknownScope as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if args.json:
        print(json.dumps(a, indent=2, default=str))
    else:
        _print_answer(a)
    return (
        0 if a["status"] in ("answered", "answered_with_warnings", "insufficient_evidence") else 3
    )


def cmd_answers(args, settings) -> int:
    from figurefootnote.answer import repository

    try:
        aid = UUID(args.answer_id)
    except ValueError:
        print("error: not an answer id", file=sys.stderr)
        return 2
    with db.connect(settings.database_url, read_only=True) as conn:
        a = repository.get(conn, aid)
    if a is None:
        print("error: no such answer", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(a, indent=2, default=str))
    else:
        _print_answer(a)
    return 0


def cmd_search(args, settings) -> int:
    from figurefootnote import retrieval
    from figurefootnote.collections_repo import UnknownScope
    from figurefootnote.index.embedding import BgeEmbedder

    embedder = BgeEmbedder.from_settings(settings)
    with db.connect(settings.database_url, read_only=True) as conn:
        try:
            res = retrieval.search(
                conn,
                embedder,
                settings,
                args.question,
                documents=args.document or None,
                collection=args.collection,
                mode=args.mode,
                limit=args.limit,
                exclude_kinds=["visual"] if args.no_visual else [],
            )
        except UnknownScope as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if args.json:
        print(json.dumps(res, indent=2, default=str))
        return 0
    for w in res["warnings"]:
        print("warning:", w, file=sys.stderr)
    for r in res["results"]:
        ranks = " ".join(f"{k}={v}" for k, v in r["scores"].items())
        derived = (
            f"  [derived: {', '.join(r['derived_from_model'])}]" if r["derived_from_model"] else ""
        )
        print(
            f"{r['rank']:>2}. {r['kind']:<8} {r['document_key']} p{r['page_no']} {ranks}{derived}"
        )
        print(f"    {r['region_url']}")
        if r["matched_rows"]:
            print(f"    rows {r['matched_rows']}")
        print("    " + r["excerpt"][:200].replace("\n", " / "))
    return 0


def _eval_answers(args, settings) -> int:
    from figurefootnote.answer import evaluation as answer_eval
    from figurefootnote.answer.providers import answer_provider_from_settings
    from figurefootnote.index.embedding import BgeEmbedder

    try:
        provider = answer_provider_from_settings(settings)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    embedder = BgeEmbedder.from_settings(settings)
    kinds = [k for k in (args.kinds or "").split(",") if k] or None
    with db.connect(settings.database_url) as conn:
        try:
            out = answer_eval.run(
                conn, _store(settings), embedder, settings, provider, Path(args.dataset),
                out_root=Path(args.out), limit=args.limit, kinds=kinds,
                images=not args.no_images, allow_held_out=args.allow_held_out,
            )  # fmt: skip
        except PermissionError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
    print((out / "report.md").read_text())
    print(f"written to {out}")
    return 0


def cmd_eval(args, settings) -> int:
    from figurefootnote import evaluation
    from figurefootnote.index.embedding import BgeEmbedder

    if args.eval_cmd == "answers":
        return _eval_answers(args, settings)
    embedder = BgeEmbedder.from_settings(settings)
    with db.connect(settings.database_url, read_only=True) as conn:
        try:
            out = evaluation.run(
                conn,
                embedder,
                settings,
                Path(args.dataset),
                modes=args.mode or ["lexical", "dense", "hybrid"],
                no_visual=args.no_visual,
                out_root=Path(args.out),
                allow_held_out=args.allow_held_out,
            )
        except PermissionError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
    print((out / "report.md").read_text())
    print(f"written to {out}")
    return 0


def cmd_doctor(args, settings) -> int:
    from figurefootnote import ops
    from figurefootnote.answer.providers import answer_provider_from_settings

    need = ("api", "ingest") if args.need == "all" else (args.need,)
    try:
        p = answer_provider_from_settings(settings)
        backend = {"ok": True, "detail": f"{p.provider}/{p.model}" if p else "none"}
    except ValueError as e:
        backend = {"ok": False, "detail": str(e)}
    try:
        with db.connect(settings.database_url, read_only=True) as conn:
            report = ops.readiness(conn, _store(settings), settings, need=need,
                                   extra={"answer_backend": backend})  # fmt: skip
    except Exception as e:
        report = {"ready": False,
                  "checks": {"database": {"ok": False, "detail": str(e)[:300]}}}  # fmt: skip
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        for name, c in report["checks"].items():
            print(f"{'ok  ' if c['ok'] else 'FAIL'} {name:<15} {c['detail']}")
        print("ready" if report["ready"] else "NOT READY")
    return 0 if report["ready"] else 1


def cmd_models(args, settings) -> int:
    from figurefootnote import ops

    if args.models_cmd == "fetch":
        res = ops.fetch_models(settings, log=lambda m: print(m, file=sys.stderr))
    else:
        res = ops.verify_models(settings)
    for m in res.values():
        print(f"{'ok  ' if m['ok'] else 'MISS'} {m['detail']}  ({', '.join(m['needed_by'])})")
    return 0 if all(m["ok"] for m in res.values()) else 1


def cmd_cache(args, settings) -> int:
    from figurefootnote import portable

    with db.connect(settings.database_url, read_only=args.cache_cmd == "export") as conn:
        if args.cache_cmd == "export":
            res = portable.export_caches(conn, Path(args.dir), all_answers=args.all)
        else:
            res = portable.import_caches(conn, Path(args.dir), only=args.only)
    print(json.dumps(res, indent=2))
    return 0


def cmd_backup(args, settings) -> int:
    from figurefootnote import portable

    store = _store(settings)
    if args.backup_cmd == "objects":
        res = portable.backup_objects(store, Path(args.out))
    else:
        res = portable.restore_objects(store, Path(args.src))
    print(json.dumps(res, indent=2))
    return 0


def cmd_documents(args, settings) -> int:
    with db.connect(settings.database_url) as conn:
        try:
            res = repo.delete_document(
                conn, _store(settings), args.key, keep_cache=args.keep_cache, dry_run=not args.yes
            )
        except LookupError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if not args.yes:
        print(
            f"would delete {res['document']}: {res['versions']} version(s), {res['builds']}"
            f" build(s), {res['answers']} stored answer(s) that quote it, and"
            f" {res['cached_results']} cached figure result(s). Re-run with --yes to delete."
        )
        return 1
    print(json.dumps(res, indent=2))
    return 0


def cmd_inspect(args, settings) -> int:
    from figurefootnote.api import queries

    with db.connect(settings.database_url, read_only=True) as conn:
        doc = queries.document_by_key(conn, args.document_key)
        if doc is None:
            print(f"no document {args.document_key!r}", file=sys.stderr)
            return 1
        build = queries.resolve_build(conn, doc["id"], args.build)
        if build is None:
            print("no active build", file=sys.stderr)
            return 1
        view = queries.page_view(conn, build["id"], args.page)
    if view is None:
        print(f"no page {args.page}", file=sys.stderr)
        return 1
    p = view["page"]
    print(
        f"{args.document_key} build={build['id']} ({build['status']}) page {p['page_no']}/"
        f"{view['page_count']}  {p['width_pt']:.0f}x{p['height_pt']:.0f}pt rot={p['rotation']} "
        f"text_source={p['text_source']} status={p['extraction_status']}"
    )
    if p["status_detail"]:
        print("  detail:", p["status_detail"])
    print(f"  render: /artifacts/{p['render_artifact_id']}")
    for e in view["elements"]:
        bbox = (
            f"[{e['bbox_l']:.0f},{e['bbox_t']:.0f},{e['bbox_r']:.0f},{e['bbox_b']:.0f}]"
            if e["bbox_l"] is not None
            else "[page]"
        )
        text = e["text"].replace("\n", " / ")
        print(
            f"  #{e['seq']:<4} {e['kind']:<11} {bbox:<22} {e['extraction_method']:<30} "
            f"{text[:70]!r}"
        )
        for lk in e["links"]:
            arrow = "->" if lk["direction"] == "out" else "of <-"
            print(f"        {lk['relation']} {arrow} #{lk['seq']} ({lk['method']})")
        if e["crop_artifact_id"]:
            print(f"        crop: /artifacts/{e['crop_artifact_id']}")
    return 0


def cmd_serve(args, settings) -> int:
    import uvicorn

    uvicorn.run(
        "figurefootnote.api.app:create_app", factory=True, host=args.host, port=args.port, workers=1
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="figurefootnote",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("migrate", help="apply database migrations")

    ing = sub.add_parser("ingest", help="ingest a local PDF or an http(s) URL")
    ing.add_argument("source")
    ing.add_argument("--document-key", help="stable slug; default derived from the source name")
    ing.add_argument("--title")
    ing.add_argument("--quiet", action="store_true", help="no start-up note on stderr")
    ing.add_argument("--rebuild", action="store_true", help="re-extract even if already built")
    ing.add_argument(
        "--allow-degraded",
        action="store_true",
        help="activate even if more pages fail than in the active build",
    )

    b = sub.add_parser("builds", help="list, activate or reap builds")
    bsub = b.add_subparsers(dest="builds_cmd", required=True)
    bl = bsub.add_parser("list")
    bl.add_argument("--document")
    ba = bsub.add_parser("activate")
    ba.add_argument("build_id")
    br = bsub.add_parser("reap")
    br.add_argument("--gc", action="store_true", help="also delete failed/abandoned builds")

    en = sub.add_parser("enrich", help="classify/describe figures of active builds, then reindex")
    en.add_argument("--document")
    en.add_argument("--rebuild", action="store_true", help="redo annotations (cache still used)")
    en.add_argument("--no-reindex", action="store_true")
    en.add_argument(
        "--backfill-context",
        action="store_true",
        help="one-off, no model calls: store the prompt context of older description results"
        " (run before `builds reap --gc`), then exit",
    )

    ri = sub.add_parser("reindex", help="build a new index version (no re-parsing)")
    g = ri.add_mutually_exclusive_group()
    g.add_argument("--document")
    g.add_argument("--build", help="index this build (activated only if it is active)")

    se = sub.add_parser("search", help="ranked evidence for a question")
    se.add_argument("question")
    se.add_argument("--document", action="append", help="scope (repeatable); default: library")
    se.add_argument("--collection", help="scope: a named collection (union with --document)")
    se.add_argument("--mode", choices=["hybrid", "lexical", "dense"], default="hybrid")
    se.add_argument("--limit", type=int, default=10)
    se.add_argument("--no-visual", action="store_true")
    se.add_argument("--json", action="store_true")

    ak = sub.add_parser("ask", help="a cited answer from the evidence (stored)")
    ak.add_argument("question")
    ak.add_argument("--document", action="append", help="scope (repeatable); default: library")
    ak.add_argument("--collection", help="scope: a named collection (union with --document)")
    ak.add_argument("--no-images", action="store_true", help="send no crops or renders")
    ak.add_argument("--json", action="store_true")

    an = sub.add_parser("answers", help="stored answers")
    ansub = an.add_subparsers(dest="answers_cmd", required=True)
    ash = ansub.add_parser("show")
    ash.add_argument("answer_id")
    ash.add_argument("--json", action="store_true")

    co = sub.add_parser("collections", help="named document collections (a scope)")
    cosub = co.add_subparsers(dest="coll_cmd", required=True)
    cc = cosub.add_parser("create")
    cc.add_argument("key")
    cc.add_argument("--title")
    for name in ("add", "remove"):
        ca = cosub.add_parser(name)
        ca.add_argument("key")
        ca.add_argument("documents", nargs="+", metavar="DOC")
    cosub.add_parser("list")

    ev = sub.add_parser("eval", help="evaluation")
    evsub = ev.add_subparsers(dest="eval_cmd", required=True)
    er = evsub.add_parser("retrieval", help="retrieval metrics on a labelled dataset")
    er.add_argument("--dataset", required=True)
    er.add_argument("--mode", action="append", choices=["hybrid", "lexical", "dense"])
    er.add_argument("--no-visual", action="store_true")
    er.add_argument("--out", default="eval/runs")
    er.add_argument("--allow-held-out", action="store_true")
    ea = evsub.add_parser("answers", help="cited-answer metrics (calls the answer provider)")
    ea.add_argument("--dataset", required=True)
    ea.add_argument("--limit", type=int, help="first N questions only")
    ea.add_argument("--kinds", help="only questions whose first gold kind is in this list,"
                    " e.g. figure,table")  # fmt: skip
    ea.add_argument("--no-images", action="store_true", help="ablation: send no images")
    ea.add_argument("--out", default="eval/runs")
    ea.add_argument("--allow-held-out", action="store_true")

    dr = sub.add_parser("doctor", help="readiness checks (database, migrations, store, models)")
    dr.add_argument("--need", choices=["api", "ingest", "all"], default="all")
    dr.add_argument("--json", action="store_true")

    mo = sub.add_parser("models", help="pinned models in the Hugging Face cache")
    mosub = mo.add_subparsers(dest="models_cmd", required=True)
    mosub.add_parser("fetch", help="download every pinned model (needs network)")
    mosub.add_parser("verify", help="check every pinned model is cached at its commit")

    ca = sub.add_parser("cache", help="export/import model-output caches (release artifacts)")
    casub = ca.add_subparsers(dest="cache_cmd", required=True)
    for name in ("export", "import"):
        c = casub.add_parser(name)
        c.add_argument("dir")
        if name == "export":
            c.add_argument("--all", action="store_true", help="include superseded eval runs")
        else:
            c.add_argument("--only", choices=["annotations", "answers"])

    bk = sub.add_parser("backup", help="object-store backup (the database: scripts/backup.sh)")
    bksub = bk.add_subparsers(dest="backup_cmd", required=True)
    bo = bksub.add_parser("objects", help="mirror the bucket to a directory")
    bo.add_argument("--out", required=True)
    br = bksub.add_parser("restore-objects", help="upload a mirror made by `backup objects`")
    br.add_argument("--from", dest="src", required=True)

    dc = sub.add_parser("documents", help="manage documents")
    dcsub = dc.add_subparsers(dest="documents_cmd", required=True)
    dd = dcsub.add_parser("delete", help="remove a document, its builds, objects and answers")
    dd.add_argument("key")
    dd.add_argument(
        "--yes", action="store_true", help="really delete (default: show what would go)"
    )
    dd.add_argument("--keep-cache", action="store_true",
                    help="keep cached figure descriptions (a re-ingest is then free)")  # fmt: skip

    ins = sub.add_parser("inspect", help="print a page's extracted evidence")
    ins.add_argument("document_key")
    ins.add_argument("--page", type=int, default=1)
    ins.add_argument("--build")

    srv = sub.add_parser("serve", help="run the inspection API (one process)")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)

    wk = sub.add_parser("worker", help="ingest PDFs uploaded in the browser (one at a time)")
    wk.add_argument("--once", action="store_true", help="exit when the queue is empty")
    wk.add_argument("--poll-s", type=float, default=2.0, help="queue poll interval")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = get_settings()
    handlers = {
        "migrate": cmd_migrate,
        "ingest": cmd_ingest,
        "builds": cmd_builds,
        "enrich": cmd_enrich,
        "reindex": cmd_reindex,
        "search": cmd_search,
        "collections": cmd_collections,
        "ask": cmd_ask,
        "doctor": cmd_doctor,
        "documents": cmd_documents,
        "cache": cmd_cache,
        "backup": cmd_backup,
        "models": cmd_models,
        "answers": cmd_answers,
        "eval": cmd_eval,
        "inspect": cmd_inspect,
        "serve": cmd_serve,
        "worker": cmd_worker,
    }
    return handlers[args.cmd](args, settings)


if __name__ == "__main__":
    sys.exit(main())
