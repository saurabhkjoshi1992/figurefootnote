"""Deterministic citation validation and answer status. No model is involved.

For each claim of a schema-valid output:
  1. IDs       every cited E#, every quote's E# and every [E#] marker in the answer text
               was supplied                                           (hard error)
  2. coverage  status "answered": at least one claim, every claim cites at least one item,
               and the answer text has at least one marker            (hard error)
  3. quotes    each quote, normalised (whitespace, case, Unicode dashes and quotes), is a
               substring of its item's evidence text                   (warning)
               - found only in the item's *derived* note (a generated description): the
                 citation is marked derived
               - an item with an image needs no quote (visual evidence)
  4. numbers   every number in the claim appears in its cited items' text or derived
               notes (printed figure values, chart data)               (warning: models
               legitimately compute differences, sums, ...)

The answer prose (what users read) is checked sentence by sentence as well:
  - a bracket that mentions an E# but is not a well-formed marker   (hard error)
  - a sentence with a number but no marker, or whose numbers are not in its own cited
    items; a sentence of 4+ words without any marker                (warning)
  - a marker in the prose that no claim cites                       (warning)
Quotes shorter than 8 characters and 2 words ("the", "1") prove nothing and count as
unverified ("too_short"). An elided quote ("a … b") is checked fragment by fragment,
every fragment included (validate-v4). Digit-hyphen-digit ("1990-1995") is read as a range, not as a
negative number.

Status: hard errors → "citation_failed" (after the one repair); otherwise "answered",
"answered_with_warnings" or "insufficient_evidence".
"""

from __future__ import annotations

import re
import unicodedata

from figurefootnote.answer.contract import EvidenceItem
from figurefootnote.enrich.provenance import numbers_in

VALIDATOR_VERSION = "validate-v4"
MARKER = re.compile(r"\[(E\d+)\]")
MARKER_LOOSE = re.compile(r"\[[^\[\]]*?E\s*\d+[^\[\]]*\]")
_RANGE = re.compile(r"(?<=\d)[-\u2010-\u2015\u2212](?=\d)")
_SENTENCE_END = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z0-9(\"'\u201c])")
MIN_QUOTE_CHARS, MIN_QUOTE_WORDS = 8, 2
_ELISION = re.compile(r"\s*(?:\u2026|\.\.\.|\[\s*\.\.\.\s*\])\s*")
MARKER_GROUP = re.compile(r"\[\s*E\s*\d+\s*(?:[,;]\s*E\s*\d+\s*)*\]")
_LOOSE_IDS = re.compile(r"E\d+")
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−﹘﹣－"), "-")
_QUOTES = {ord("‘"): "'", ord("’"): "'", ord("“"): '"', ord("”"): '"'}


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").translate(_DASHES).translate(_QUOTES)
    t = t.replace("­", "")  # soft hyphen
    return " ".join(t.lower().split())


def _short(nq: str) -> bool:
    return len(nq) < MIN_QUOTE_CHARS and len(nq.split()) < MIN_QUOTE_WORDS


def quote_status(quote: str, text_norm: str, derived_norm: str) -> str:
    """verified | verified_derived | unverified | too_short.

    An elided quote ("a … b", "a ... b") is checked fragment by fragment: every non-empty
    fragment must be in the evidence text (or, for verified_derived, in the text or the
    derived note), short ones included, so "the model was … not … accurate" cannot pass
    by dropping "not" (validate-v4). A quote whose fragments are all too short to prove
    anything is too_short."""
    fragments = [f for f in (normalise(x) for x in _ELISION.split(quote or "")) if f]
    if not fragments or all(_short(f) for f in fragments):
        return "too_short"
    if all(f in text_norm for f in fragments):
        return "verified"
    if all(f in text_norm or f in derived_norm for f in fragments):
        return "verified_derived"
    return "unverified"


def markers_in(text: str) -> list[str]:
    """Every E# inside square brackets, including grouped forms like [E1, E2]."""
    out = []
    for m in MARKER_GROUP.finditer(text or ""):
        out += [x.replace(" ", "") for x in _LOOSE_IDS.findall(m.group().replace(" ", ""))]
    return out


def numbers_of(text: str) -> set[float]:
    """Numbers in text, with [E#] markers removed and digit ranges split."""
    return numbers_in(_RANGE.sub(" to ", MARKER_LOOSE.sub(" ", text or "")))


_claim_numbers = numbers_of


def sentences(text: str) -> list[str]:
    """Answer prose split into sentences; markers stay with the sentence they end."""
    return [t for t in _SENTENCE_END.split((text or "").strip()) if t.strip()]


def malformed_markers(text: str) -> list[str]:
    return [m.group() for m in MARKER_LOOSE.finditer(text or "")
            if not MARKER_GROUP.fullmatch(m.group())]  # fmt: skip


def validate(output: dict, evidence: list[EvidenceItem]) -> dict:
    """Validate a schema-valid output against the evidence package that was sent."""
    items = {e.id: e for e in evidence}
    text_norm = {e.id: normalise(e.text) for e in evidence}
    derived_norm = {e.id: normalise(e.derived or "") for e in evidence}
    nums_text = {e.id: numbers_of(e.text) for e in evidence}
    nums_derived = {e.id: numbers_of(e.derived or "") for e in evidence}
    hard: list[str] = []
    warnings: list[str] = []
    counts = dict.fromkeys(
        ("citations", "valid_citations", "quotes", "quotes_verified", "claims_with_numbers",
         "numbers_supported", "sentences", "sentences_cited", "sentences_with_numbers",
         "sentence_numbers_supported"), 0,
    )  # fmt: skip
    claims_report = []

    answered = output["status"] == "answered"
    if answered and not output["claims"]:
        hard.append("status is answered but there are no claims")
    answer_markers = markers_in(output["answer"])
    for m in answer_markers:
        if m not in items:
            hard.append(f"answer text cites {m}, which was not supplied")
    if answered and not answer_markers:
        hard.append("answer text has no [E#] citation marker")
    for bad in malformed_markers(output["answer"]):
        hard.append(f"malformed citation marker {bad!r}; use [E1] or [E1, E2]")

    for ci, claim in enumerate(output["claims"]):
        cites = list(dict.fromkeys(claim["citations"]))  # de-duplicated, in order
        quotes_by_item: dict[str, list[str]] = {}
        for q in claim["quotes"]:
            if q["evidence"] not in items:
                hard.append(f"claim {ci + 1} quotes {q['evidence']}, which was not supplied")
                continue
            quotes_by_item.setdefault(q["evidence"], []).append(q["quote"])
            if q["evidence"] not in cites:
                cites.append(q["evidence"])  # a quoted item is a cited item
        if answered and not cites:
            hard.append(f"claim {ci + 1} has no citation")
        valid = [c for c in cites if c in items]
        for c in cites:
            if c not in items:
                hard.append(f"claim {ci + 1} cites {c}, which was not supplied")

        numbers = _claim_numbers(claim["text"])
        pool_text = set().union(*(nums_text[c] for c in valid)) if valid else set()
        pool_all = pool_text | (set().union(*(nums_derived[c] for c in valid)) if valid else set())
        numbers_ok = numbers <= pool_all
        numbers_derived_only = numbers_ok and bool(numbers) and not numbers <= pool_text
        if numbers:
            counts["claims_with_numbers"] += 1
            counts["numbers_supported"] += numbers_ok
            if not numbers_ok:
                missing = sorted(numbers - pool_all)
                warnings.append(
                    f"claim {ci + 1}: number(s) {', '.join(f'{n:g}' for n in missing)}"
                    " not found in the cited evidence"
                )

        cit_reports = []
        for c in cites:
            counts["citations"] += 1
            rep = {"marker": c, "valid": c in items, "quote": None, "quote_status": "none",
                   "visual": False, "derived": False}  # fmt: skip
            if c not in items:
                cit_reports.append(rep)
                continue
            counts["valid_citations"] += 1
            item = items[c]
            rep["visual"] = item.image is not None
            qs = quotes_by_item.get(c, [])
            if qs:
                statuses = []
                for quote in qs:
                    counts["quotes"] += 1
                    statuses.append(quote_status(quote, text_norm[c], derived_norm[c]))
                counts["quotes_verified"] += sum(
                    s in ("verified", "verified_derived") for s in statuses
                )
                rep["quote"] = " … ".join(qs)
                rep["quote_status"] = (
                    "unverified"
                    if "unverified" in statuses or "too_short" in statuses
                    else "verified_derived"
                    if all(s == "verified_derived" for s in statuses)
                    else "verified"
                )
                if rep["quote_status"] == "unverified":
                    why = "too short to verify" if "too_short" in statuses else "not in its text"
                    warnings.append(f"claim {ci + 1}: a quote from {c} is {why}")
            elif not rep["visual"]:
                warnings.append(f"claim {ci + 1}: no quote given for text evidence {c}")
            rep["derived"] = rep["quote_status"] == "verified_derived" or (
                numbers_derived_only and bool(item.derived)
            )
            rep["numbers_supported"] = numbers_ok if numbers else None
            cit_reports.append(rep)
        claims_report.append(
            {"text": claim["text"], "citations": cit_reports,
             "numbers": sorted(numbers), "numbers_supported": numbers_ok if numbers else None}
        )  # fmt: skip

    # The prose users read, sentence by sentence.
    claim_cited = {c["marker"] for cr in claims_report for c in cr["citations"]}
    for m in dict.fromkeys(answer_markers):
        if m in items and m not in claim_cited:
            warnings.append(f"answer cites {m}, but no claim cites it")
    for si, sent in enumerate(sentences(output["answer"]), 1):
        counts["sentences"] += 1
        cited = [m for m in markers_in(sent) if m in items]
        nums = numbers_of(sent)
        if cited:
            counts["sentences_cited"] += 1
        if nums:
            counts["sentences_with_numbers"] += 1
            pool = set().union(*(nums_text[c] | nums_derived[c] for c in cited)) if cited else set()
            if nums <= pool:
                counts["sentence_numbers_supported"] += 1
            elif not cited:
                warnings.append(f"answer sentence {si} has numbers but no citation")
            else:
                missing = ", ".join(f"{n:g}" for n in sorted(nums - pool))
                warnings.append(
                    f"answer sentence {si}: number(s) {missing} not in its cited evidence"
                )
        elif not cited and answered and len(sent.split()) >= 4:
            warnings.append(f"answer sentence {si} has no citation")

    if hard:
        status = "citation_failed"
    elif not answered:
        status = "insufficient_evidence"
    else:
        status = "answered_with_warnings" if warnings else "answered"
    return {
        "status": status,
        "hard_errors": hard,
        "warnings": warnings,
        "claims": claims_report,
        "counts": counts,
    }
