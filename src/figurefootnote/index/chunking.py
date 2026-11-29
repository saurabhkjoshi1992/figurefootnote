"""Evidence elements -> searchable representations. Pure functions, no I/O.

Four kinds, all deterministic for the same input and tokenizer:

  prose_chunk  body paragraphs, list items, formulas, footnotes, unlinked captions, packed
               up to PROSE_TOKENS, never across a heading or page boundary, with a
               1-element overlap, prefixed with the heading path ("6 Results › 6.1 ...").
  table_rows   header-aware row groups: a "Columns:" line plus `Header: value` pairs per
               row, caption and footnotes prefixed, up to TABLE_TOKENS per group.
  page_text    every page's text in reading order (the PDF text layer when the parser
               produced nothing), so degraded pages are still searchable.
  visual       caption, figure class, printed text inside the figure, and the generated
               description and chart summary (marked derived_from_model).

Anything longer than its budget is split: prose on sentence boundaries, table rows into
cell windows that repeat the row's first cell, and as a last resort into token windows.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import UUID

CHUNKER_VERSION = "chunk-v3"  # v3: table caption/notes capped; v2: long cells split once

PROSE_TOKENS = 350  # BGE's hard limit is 512, including the query/passage overhead
TABLE_TOKENS = 300
PAGE_TOKENS = 480
VISUAL_TOKENS = 480

PROSE_KINDS = {"paragraph", "list_item", "formula", "footnote", "code", "caption", "other"}
HEADING_KINDS = {"heading", "title"}
# A "heading" longer than this is a paragraph the parser mislabelled (stage-1 failure #8);
# it is packed as prose instead of becoming the heading path of everything after it.
MAX_HEADING_WORDS = 15
SKIP_IN_PAGE_TEXT: set[str] = set()  # page_text keeps headers/footers on purpose

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_NUMBERED = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s+\S")


class Tokenizer(Protocol):
    def count(self, text: str) -> int: ...
    def windows(self, text: str, max_tokens: int) -> list[str]: ...


class WhitespaceTokenizer:
    """One token per whitespace-separated word. Used by unit tests."""

    def count(self, text: str) -> int:
        return len(text.split())

    def windows(self, text: str, max_tokens: int) -> list[str]:
        words = text.split()
        return [" ".join(words[i : i + max_tokens]) for i in range(0, len(words), max_tokens)]


@dataclass
class Rep:
    kind: str
    page_id: UUID
    page_no: int
    text: str
    method: str
    element_ids: list[UUID]
    token_count: int = 0
    derived_from_model: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class BuildContent:
    """What the chunkers read: rows of one build, as dicts straight from SQL."""

    pages: list[dict]  # id, page_no, raw_text, extraction_status
    elements: list[dict]  # id, page_id, page_no, seq, kind, content_layer, text, payload
    links: list[dict] = field(default_factory=list)  # from_element_id, to_element_id, relation
    # element_id -> {"classification": {...}, "description": {...}, "description_model": str,
    #                "description_stale": True when the description predates the context}
    annotations: dict[UUID, dict] = field(default_factory=dict)


# -- helpers ------------------------------------------------------------------------------


def _split_long(text: str, budget: int, tok: Tokenizer) -> list[str]:
    """Split text that exceeds budget: sentences first, then token windows."""
    if tok.count(text) <= budget:
        return [text]
    parts: list[str] = []
    cur = ""
    for sent in _SENTENCE.split(text):
        if tok.count(sent) > budget:
            if cur:
                parts.append(cur)
                cur = ""
            parts.extend(tok.windows(sent, budget))
            continue
        trial = f"{cur} {sent}".strip()
        if cur and tok.count(trial) > budget:
            parts.append(cur)
            cur = sent
        else:
            cur = trial
    if cur:
        parts.append(cur)
    return parts


def _heading_depth(text: str) -> int | None:
    m = _NUMBERED.match(text)
    return len(m.group(1).split(".")) if m else None


class _HeadingPath:
    """Heading path from numbering ("6", "6.1"); unnumbered headings sit at depth 1.

    The parser does not give reliable heading levels, so numbering is the only signal.
    """

    def __init__(self) -> None:
        self.title: str | None = None
        self.stack: list[tuple[int, str]] = []

    def push(self, kind: str, text: str) -> None:
        text = " ".join(text.split())
        if kind == "title":
            self.title, self.stack = text, []
            return
        depth = _heading_depth(text) or 1
        self.stack = [(d, t) for d, t in self.stack if d < depth]
        self.stack.append((depth, text))

    def path(self) -> list[str]:
        return ([self.title] if self.title else []) + [t for _, t in self.stack]


def _pack(units: list[tuple[UUID, str]], budget: int, tok: Tokenizer, overlap: bool):
    """Greedy packing of (element_id, text) units into chunks under budget tokens.

    With overlap, a new chunk starts with the previous chunk's last unit when that chunk
    had at least two units and the carried unit still leaves room for the next one.
    """
    chunks: list[list[tuple[UUID, str]]] = []
    cur: list[tuple[UUID, str]] = []
    cur_tokens = 0
    for unit in units:
        n = tok.count(unit[1])
        if cur and cur_tokens + n > budget:
            chunks.append(cur)
            carry = cur[-1] if overlap and len(cur) >= 2 else None
            if carry is not None and tok.count(carry[1]) + n <= budget:
                cur, cur_tokens = [carry], tok.count(carry[1])
            else:
                cur, cur_tokens = [], 0
        cur.append(unit)
        cur_tokens += n
    if cur:
        chunks.append(cur)
    return chunks


def _unique(ids: list[UUID]) -> list[UUID]:
    seen: set[UUID] = set()
    return [i for i in ids if not (i in seen or seen.add(i))]


# -- prose --------------------------------------------------------------------------------


def prose_chunks(content: BuildContent, tok: Tokenizer, budget: int = PROSE_TOKENS) -> list[Rep]:
    linked_captions = {lk["to_element_id"] for lk in content.links if lk["relation"] == "caption"}
    path = _HeadingPath()
    reps: list[Rep] = []

    run: list[dict] = []
    run_heading: UUID | None = None
    run_heading_page: UUID | None = None
    run_path: list[str] = []

    def flush() -> None:
        nonlocal run, run_heading
        if not run:
            return
        prefix = " › ".join(run_path)
        head = f"{prefix}\n" if prefix else ""
        room = max(budget - tok.count(head), budget // 2)
        units: list[tuple[UUID, str]] = []
        for el in run:
            for part in _split_long(el["text"].strip(), room, tok):
                units.append((el["id"], part))
        for i, chunk in enumerate(_pack(units, room, tok, overlap=True)):
            ids = [u[0] for u in chunk]
            if i == 0 and run_heading is not None:
                ids = [run_heading, *ids]
            text = head + "\n".join(u[1] for u in chunk)
            reps.append(
                Rep(
                    "prose_chunk",
                    run[0]["page_id"],
                    run[0]["page_no"],
                    text,
                    "section_pack",
                    _unique(ids),
                    meta={"heading_path": run_path, "part": i},
                )
            )
        run, run_heading = [], None

    for el in content.elements:
        if el["content_layer"] != "body":
            continue
        is_heading = el["kind"] in HEADING_KINDS
        if is_heading and len(el["text"].split()) <= MAX_HEADING_WORDS:
            flush()
            path.push(el["kind"], el["text"])
            run_heading = el["id"] if el["text"].strip() else None
            run_path = path.path()
            run_heading_page = el["page_id"]
            continue
        if (el["kind"] not in PROSE_KINDS and not is_heading) or not el["text"].strip():
            continue
        if el["id"] in linked_captions:
            continue  # covered by its table or figure, whatever the parser labelled it
        if run and run[0]["page_id"] != el["page_id"]:
            flush()
        if not run:
            run_path = path.path()
            if run_heading is not None and run_heading_page != el["page_id"]:
                run_heading = None  # heading on an earlier page: path prefix only
        run.append(el)
    flush()
    return reps


# -- tables -------------------------------------------------------------------------------


def _grid(payload: dict) -> list[list[str]]:
    n_rows, n_cols = payload.get("num_rows", 0), payload.get("num_cols", 0)
    grid = [[""] * n_cols for _ in range(n_rows)]
    for c in payload.get("cells", []):
        for r in range(c["r"], min(c["r"] + c["rs"], n_rows)):
            for k in range(c["c"], min(c["c"] + c["cs"], n_cols)):
                grid[r][k] = " ".join(c["text"].split())
    return grid


def _column_headers(grid: list[list[str]], header_rows: list[int]) -> list[str]:
    headers = []
    for k in range(len(grid[0]) if grid else 0):
        parts: list[str] = []
        for r in header_rows:
            t = grid[r][k]
            if t and (not parts or parts[-1] != t):
                parts.append(t)
        headers.append(" / ".join(parts))
    return headers


def table_reps(
    table: dict,
    captions: list[dict],
    footnotes: list[dict],
    tok: Tokenizer,
    budget: int = TABLE_TOKENS,
) -> list[Rep]:
    payload = table.get("payload") or {}
    cap = " ".join(" ".join(c["text"].split()) for c in captions)
    notes = " ".join(" ".join(f["text"].split()) for f in footnotes)
    # The head repeats in every group, so long captions/notes are cut to a third of the
    # budget each (the full text stays in the evidence and in page_text).
    cap = (tok.windows(cap, budget // 3) or [""])[0] if tok.count(cap) > budget // 3 else cap
    notes = (
        (tok.windows(notes, budget // 3) or [""])[0] if tok.count(notes) > budget // 3 else notes
    )
    evidence = [table["id"], *(c["id"] for c in captions), *(f["id"] for f in footnotes)]

    grid = _grid(payload) if payload.get("cells") else []
    header_rows = [r for r in payload.get("header_rows", []) if r < len(grid)]
    if len(header_rows) >= len(grid):
        header_rows = []  # an all-header grid carries no row structure
    headers = _column_headers(grid, header_rows) if header_rows else []

    head = "Table" + (f": {cap}" if cap else "") + "\n"
    if notes:
        head += f"Notes: {notes}\n"
    if headers and any(headers):
        head += "Columns: " + " | ".join(h or f"col{k + 1}" for k, h in enumerate(headers)) + "\n"
    room = max(budget - tok.count(head), budget // 2)

    def rep(lines: list[str], meta: dict) -> Rep:
        return Rep(
            "table_rows",
            table["page_id"],
            table["page_no"],
            head + "\n".join(lines),
            "header_rows",
            list(evidence),
            meta=meta,
        )

    body = [r for r in range(len(grid)) if r not in set(header_rows)]
    if not body:  # no usable grid: fall back to the element text (or the caption alone)
        text = " ".join(table.get("text", "").split())
        parts = _split_long(text, room, tok) if text else [""]
        return [rep([p] if p else [], {"rows": None, "part": i}) for i, p in enumerate(parts)]

    # Each row becomes one or more lines; an over-long row is split into cell windows.
    lines: list[tuple[int, str]] = []
    for r in body:
        cells = grid[r]
        if headers:
            pairs = [
                f"{headers[k] or f'col{k + 1}'}: {v}" if headers[k] else v
                for k, v in enumerate(cells)
                if v
            ]
            sep = "; "
        else:
            pairs, sep = [v for v in cells if v], " | "
        if not pairs:
            continue
        line = sep.join(pairs)
        if tok.count(line) <= room:
            lines.append((r, line))
            continue
        # Over-long row: cell windows that repeat the row's first cell (its label), but
        # only when that cell is short; otherwise split the row text itself.
        first = pairs[0] if len(pairs) > 1 else None
        if first is not None and 2 * tok.count(first) <= room:
            piece_budget = room - tok.count(first) - 1
            window: list[str] = []
            for pair in pairs[1:]:
                for piece in _split_long(pair, piece_budget, tok):
                    if window and tok.count(sep.join([first, *window, piece])) > room:
                        lines.append((r, sep.join([first, *window])))
                        window = []
                    window.append(piece)
            if window:
                lines.append((r, sep.join([first, *window])))
        else:
            lines.extend((r, piece) for piece in _split_long(line, room, tok))

    groups: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    cur_tokens = 0
    for item in lines:
        n = tok.count(item[1])
        if cur and cur_tokens + n > room:
            groups.append(cur)
            cur, cur_tokens = [], 0
        cur.append(item)
        cur_tokens += n
    if cur:
        groups.append(cur)
    if not groups:
        return [rep([], {"rows": None, "part": 0})]
    return [
        rep([t for _, t in g], {"rows": [g[0][0], g[-1][0]], "part": i})
        for i, g in enumerate(groups)
    ]


# -- page text ----------------------------------------------------------------------------


def _element_text(el: dict) -> str:
    text = el["text"].strip()
    if not text and el["kind"] == "picture":
        text = " ".join(t["text"] for t in (el.get("payload") or {}).get("child_texts", []))
    return " ".join(text.split()) if el["kind"] != "table" else text


def page_text_reps(content: BuildContent, tok: Tokenizer, budget: int = PAGE_TOKENS) -> list[Rep]:
    by_page: dict[UUID, list[dict]] = defaultdict(list)
    for el in content.elements:
        by_page[el["page_id"]].append(el)
    reps: list[Rep] = []
    for page in content.pages:
        els = [e for e in by_page.get(page["id"], []) if _element_text(e)]
        if els:
            units = [
                (e["id"], part) for e in els for part in _split_long(_element_text(e), budget, tok)
            ]
            method = "elements"
        elif page.get("raw_text", "").strip():
            raw = " ".join(page["raw_text"].split())
            units = [(None, p) for p in _split_long(raw, budget, tok)]
            method = "pdf_text_layer"
        else:
            units, method = [(None, "(no text on this page)")], "empty_page"
        for i, chunk in enumerate(_pack(units, budget, tok, overlap=False)):
            reps.append(
                Rep(
                    "page_text",
                    page["id"],
                    page["page_no"],
                    "\n".join(u[1] for u in chunk),
                    method,
                    _unique([u[0] for u in chunk if u[0] is not None]),
                    meta={"part": i},
                )
            )
    return reps


# -- visual -------------------------------------------------------------------------------


def chart_summary(chart: dict | None, max_points: int = 40) -> str:
    if not chart:
        return ""
    lines = []
    if chart.get("chart_type"):
        lines.append(f"Chart type: {chart['chart_type']}")
    for axis in ("x_axis", "y_axis"):
        a = chart.get(axis) or {}
        unit = f"({a['unit']})" if a.get("unit") else None
        label = " ".join(x for x in (a.get("label"), unit) if x)
        if label:
            lines.append(f"{axis[0].upper()} axis: {label}")
    shown = 0
    for s in chart.get("series") or []:
        pts = []
        for p in s.get("points") or []:
            if shown >= max_points:
                break
            val = p.get("y_text") or ("" if p.get("y") is None else f"{p['y']:g}")
            if val:
                pts.append(f"{p.get('x') or '?'}={val} [{p.get('value_status', 'unknown')}]")
                shown += 1
        if pts:
            lines.append(f"Series {s.get('name') or '?'}: " + ", ".join(pts))
    return "\n".join(lines)


def visual_reps(
    picture: dict,
    captions: list[dict],
    annotation: dict | None,
    tok: Tokenizer,
    budget: int = VISUAL_TOKENS,
) -> list[Rep]:
    ann = annotation or {}
    cls = (ann.get("classification") or {}).get("label")
    desc = ann.get("description") or {}
    printed = " ".join(t["text"] for t in (picture.get("payload") or {}).get("child_texts", []))
    lines = []
    cap = " ".join(" ".join(c["text"].split()) for c in captions)
    lines.append("Figure" + (f": {cap}" if cap else ""))
    cls_model = ann.get("classification_model")
    if cls:
        by = f" (classified by {cls_model})" if cls_model else ""
        lines.append(f"Figure type{by}: {cls.replace('_', ' ')}")
    if printed.strip():
        lines.append("Printed text in figure: " + " ".join(printed.split()))
    models = [cls_model] if cls and cls_model else []
    if desc.get("description"):
        model = ann.get("description_model")
        models.insert(0, model)
        when = " for an earlier caption or context" if ann.get("description_stale") else ""
        lines.append(f"Description (generated by {model}{when}): {desc['description']}")
        if desc.get("labels"):
            lines.append("Labels (generated): " + ", ".join(desc["labels"]))
        summary = chart_summary(desc.get("chart"))
        if summary:
            lines.append(summary)
    text = "\n".join(lines)
    evidence = [picture["id"], *(c["id"] for c in captions)]
    return [
        Rep(
            "visual",
            picture["page_id"],
            picture["page_no"],
            part,
            "figure_card",
            list(evidence),
            derived_from_model=", ".join(m for m in models if m) or None,
            meta={"figure_class": cls, "part": i},
        )
        for i, part in enumerate(_split_long(text, budget, tok))
    ]


# -- everything ---------------------------------------------------------------------------


def chunk_build(content: BuildContent, tok: Tokenizer) -> list[Rep]:
    """All representations of a build, in a deterministic order, with token counts."""
    by_id = {e["id"]: e for e in content.elements}
    related: dict[tuple[UUID, str], list[dict]] = defaultdict(list)
    for lk in content.links:
        target = by_id.get(lk["to_element_id"])
        if target is not None:
            related[(lk["from_element_id"], lk["relation"])].append(target)
    for v in related.values():
        v.sort(key=lambda e: e["seq"])

    reps = prose_chunks(content, tok)
    for el in content.elements:
        if el["kind"] == "table":
            reps += table_reps(
                el, related[(el["id"], "caption")], related[(el["id"], "footnote")], tok
            )
        elif el["kind"] == "picture":
            reps += visual_reps(
                el, related[(el["id"], "caption")], content.annotations.get(el["id"]), tok
            )
    reps += page_text_reps(content, tok)
    for r in reps:
        r.token_count = tok.count(r.text)
    return reps
