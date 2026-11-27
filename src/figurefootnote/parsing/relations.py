"""Generic caption and footnote linking for tables and figures.

Layout parsers often detect a caption as plain text and leave it unlinked. These rules
recover the link from geometry plus a printed label, without document-specific logic:

* caption: a text element on the same page, vertically adjacent to a table or picture,
  overlapping it horizontally, whose text starts with a label such as "Table 3",
  "Fig. 2b" or "Exhibit IV". Table labels only attach to tables and figure labels to
  pictures; neutral labels ("Exhibit", "Chart") attach to either.
* footnote: consecutive text elements directly below a table whose text starts with a
  footnote marker (*, †, a), ¹, "Note:", "Source:").

Links found this way carry method "heuristic.<rule>" so they are never confused with
links the parser asserted. The label vocabulary is English; other languages fall back
to unlinked (but still stored) caption text.
"""

from __future__ import annotations

import re
from collections import defaultdict

from figurefootnote.parsing.model import ParsedElement, ParsedLink

_NUM = r"(?-i:\d+(?:[.\-]\d+)*[a-z]?|[IVXLC]+|[A-Z](?:\.\d+)?)"  # case-sensitive
_TABLE_WORDS = r"(?:table|tab\.)"
_FIGURE_WORDS = r"(?:figure|fig\.?|plate|diagram|graph|map|illustration|scheme)"
_NEUTRAL_WORDS = r"(?:exhibit|chart)"
CAPTION_RE = re.compile(
    rf"^\s*(?P<word>{_TABLE_WORDS}|{_FIGURE_WORDS}|{_NEUTRAL_WORDS})\s*{_NUM}\b",
    re.IGNORECASE,
)
FOOTNOTE_RE = re.compile(
    r"^\s*(?:[*†‡§¶#]+|\(?[a-z]\)|[¹²³⁴⁵⁶⁷⁸⁹⁰]+|\(?\d{1,2}\)|notes?\s*:|sources?\s*:)",
    re.IGNORECASE,
)
TEXT_KINDS = {"paragraph", "caption", "footnote", "heading", "other"}


def _caption_target_kind(text: str) -> set[str]:
    m = CAPTION_RE.match(text)
    if not m:
        return set()
    word = m.group("word").lower()
    if re.fullmatch(_TABLE_WORDS, word):
        return {"table"}
    if re.fullmatch(_FIGURE_WORDS, word):
        return {"picture"}
    return {"table", "picture"}


def _h_overlap(a, b) -> float:
    return max(0.0, min(a.r, b.r) - max(a.l, b.l))


def _gap(target, el) -> float:
    """Vertical gap between target and el (positive when separated)."""
    if el.bbox.b <= target.bbox.t:  # el above
        return target.bbox.t - el.bbox.b
    if el.bbox.t >= target.bbox.b:  # el below
        return el.bbox.t - target.bbox.b
    return -1.0  # overlapping vertically: not adjacent


def infer_links(
    elements: list[ParsedElement],
    existing: list[ParsedLink],
    page_heights: dict[int, float],
    max_gap_frac: float = 0.05,
    min_gap_pt: float = 28.0,
) -> list[ParsedLink]:
    has_caption = {lk.from_ref for lk in existing if lk.relation == "caption"}
    taken = {lk.to_ref for lk in existing}
    by_page: dict[int, list[ParsedElement]] = defaultdict(list)
    for el in elements:
        if el.bbox is not None:
            by_page[el.page_no].append(el)

    links: list[ParsedLink] = []
    for page_no, els in by_page.items():
        max_gap = max(min_gap_pt, max_gap_frac * page_heights.get(page_no, 792.0))
        targets = [e for e in els if e.kind in ("table", "picture") and e.part_index == 0]
        texts = [e for e in els if e.kind in TEXT_KINDS and e.text.strip()]

        # Captions: nearest labelled text per target.
        for tgt in targets:
            if tgt.ref in has_caption:
                continue
            best: tuple[float, ParsedElement] | None = None
            for el in texts:
                if el.ref in taken or tgt.kind not in _caption_target_kind(el.text):
                    continue
                gap = _gap(tgt, el)
                adjacent = 0 <= gap <= max_gap and _h_overlap(tgt.bbox, el.bbox) > 0
                if adjacent and (best is None or gap < best[0]):
                    best = (gap, el)
            if best:
                taken.add(best[1].ref)
                links.append(
                    ParsedLink(tgt.ref, best[1].ref, "caption", "heuristic.adjacent_label")
                )

        # Footnotes: marker-led text directly below a table, chained downward.
        for tgt in (t for t in targets if t.kind == "table"):
            below = sorted(
                (e for e in texts if e.ref not in taken and e.bbox.t >= tgt.bbox.b - 1),
                key=lambda e: e.bbox.t,
            )
            edge = tgt.bbox.b
            for el in below[:4]:
                if el.bbox.t - edge > max_gap or _h_overlap(tgt.bbox, el.bbox) <= 0:
                    break
                if not FOOTNOTE_RE.match(el.text):
                    break
                taken.add(el.ref)
                links.append(ParsedLink(tgt.ref, el.ref, "footnote", "heuristic.marker_below"))
                edge = el.bbox.b
    return links
