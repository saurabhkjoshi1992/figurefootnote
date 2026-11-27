"""figurefootnote command line.

figurefootnote migrate
figurefootnote ingest PATH_OR_URL [--document-key K] [--title T] [--rebuild] [--allow-degraded]
figurefootnote builds list [--document K]
figurefootnote builds activate BUILD_ID          # roll back / forward
figurefootnote builds reap [--gc]                # abandoned builds of dead processes
figurefootnote inspect DOCUMENT_KEY [--page N] [--build ID]
figurefootnote serve [--host H] [--port P]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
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
    # Imported lazily: Docling pulls in torch, which the other commands do not need.
    from figurefootnote.ingest.fetch import FetchError
    from figurefootnote.ingest.pipeline import Ingestor
    from figurefootnote.parsing.docling_parser import DoclingParser
    from figurefootnote.pdf import PdfError

    ingestor = Ingestor(settings, _store(settings), DoclingParser(settings))
    try:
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
            prev = repo.activate(conn, UUID(args.build_id))
            print(f"active: {args.build_id} (previous: {prev})")
            return 0
        if args.builds_cmd == "reap":
            reaped = repo.reap_abandoned(conn)
            print(f"marked abandoned: {[str(b) for b in reaped]}")
            if args.gc:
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

    ins = sub.add_parser("inspect", help="print a page's extracted evidence")
    ins.add_argument("document_key")
    ins.add_argument("--page", type=int, default=1)
    ins.add_argument("--build")

    srv = sub.add_parser("serve", help="run the inspection API (one process)")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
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
        "inspect": cmd_inspect,
        "serve": cmd_serve,
    }
    return handlers[args.cmd](args, settings)


if __name__ == "__main__":
    sys.exit(main())
