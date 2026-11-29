"""Answer evaluation: the dev set in, a reproducible report out. No LLM judge.

Dataset lines extend the retrieval format (`evaluation.py`):

  {"id": "q040", "question": "...", "scope": {"documents": ["report"]},
   "gold": [{...}], "key_facts": ["1110"], "answerable": true, ...}
  {"id": "u003", "question": "...", "gold": [], "key_facts": [], "answerable": false, ...}

key_facts: each fact is a string or a list of alternatives (any one suffices).
  numeric fact  ("1110", "0.98")  the number must appear among the answer's numbers
                                  (commas ignored; [E#] markers are not numbers;
                                  scientific forms count: 1e-4, 1 x 10^-4, 10⁻⁴)
  text fact     ("field team B")  case-, space- and punctuation-insensitive substring
A question with an empty key_facts list is not scored for key-fact accuracy (search-style
prompts such as "Prandtl-Meyer expansion" have no single required fact).

Metrics (overall and by gold kind):
  citation validity      valid / all citations, and the share of answers whose citations
                         are all valid; for the first request and after the repair
  status distribution
  gold citation rate     answered questions citing at least one gold region (page level too)
  key-fact accuracy      answered, and every key fact present
  abstention             insufficient_evidence on unanswerables (false-premise ones
                         excluded); false abstention on answerables
  false premise          `false_premise: true` questions are handled when the model
                         abstains, or answers with every key fact of the correction
  quote-verified and numbers-supported rates, tokens, latency, HTTP attempts
"""

from __future__ import annotations

import json
import platform
import re
import statistics
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from figurefootnote import evaluation as retrieval_eval
from figurefootnote.answer.package import limits_for
from figurefootnote.answer.validate import MARKER_GROUP
from figurefootnote.enrich.provenance import numbers_in
from figurefootnote.providers import registry
from figurefootnote.providers.base import CallBudget

ANSWERED = ("answered", "answered_with_warnings")
_NUMBER = re.compile(r"^[-+−]?\d[\d,]*(?:\.\d+)?$")


_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SUP_RUN = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+")
_SCI = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:[eE]\s*([-+−]?\d+)\b|[×x·*]\s*10\s*\^\s*\{?([-+−]?\d+)\}?)"
)
_POW10 = re.compile(r"(?<![\w.])10\s*\^\s*\{?([-+−]?\d+)\}?")


def answer_numbers(text: str) -> set[float]:
    """Numbers in an answer, scientific notation included: 1e-4, 1 x 10^-4, 10^-4, 10⁻⁴."""
    t = _SUP_RUN.sub(lambda m: "^" + m.group().translate(_SUPERSCRIPT), text or "")
    nums = set(numbers_in(t))
    for m in _SCI.finditer(t):
        exp = (m.group(2) or m.group(3)).replace("−", "-")
        nums.add(round(float(m.group(1)) * 10 ** int(exp), 12))
    for m in _POW10.finditer(t):
        nums.add(round(10 ** int(m.group(1).replace("−", "-")), 12))
    return {round(n, 9) for n in nums}


def _alnum(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", unicodedata.normalize("NFKC", text or "").lower())


def fact_present(answer: str, fact) -> bool:
    alternatives = fact if isinstance(fact, list) else [fact]
    text = MARKER_GROUP.sub(" ", answer or "")
    nums = answer_numbers(text)
    for alt in alternatives:
        alt = str(alt).strip()
        if _NUMBER.match(alt):
            if numbers_in(alt) <= nums:
                return True
        elif _alnum(alt) and _alnum(alt) in _alnum(text):
            return True
    return False


def _gold_cited(answer: dict, gold: list[dict], level: str) -> bool:
    cited = {c["marker"] for c in answer["citations"]}
    ev = [e for e in answer["evidence"] if e["id"] in cited]
    return any(retrieval_eval.matches(e, g, level) for e in ev for g in gold)


def score(q: dict, a: dict) -> dict:
    """Per-question outcome (all booleans/numbers, aggregated later)."""
    v = a["validation"] or {}
    reqs = v.get("requests") or []
    first = reqs[0] if reqs else None  # an error entry counts as 0 valid of 0
    final = v.get("counts") or {}
    answerable = q.get("answerable", True)
    answered = a["status"] in ANSWERED
    facts = q.get("key_facts") or []
    row = {
        "id": q["id"],
        "question": q["question"],
        "answerable": answerable,
        "gold_kind": q["gold"][0].get("kind", "text") if q["gold"] else "unanswerable",
        "status": a["status"],
        "answer_id": str(a["id"]),
        "cache_hit": bool(a.get("cache_hit")),
        "answer": a["answer_text"],
        "repaired": bool(v.get("repaired")),
        "citations_first": (first or {}).get("counts", {}).get("citations"),
        "valid_first": (first or {}).get("counts", {}).get("valid_citations"),
        "citations": final.get("citations"),
        "valid": final.get("valid_citations"),
        "quotes": final.get("quotes", 0),
        "quotes_verified": final.get("quotes_verified", 0),
        "claims_with_numbers": final.get("claims_with_numbers", 0),
        "numbers_supported": final.get("numbers_supported", 0),
        "attempts": a["attempts"],
        "latency_ms": a["latency_ms"],
        "prompt_tokens": (a["usage"] or {}).get("prompt_tokens"),
        "completion_tokens": (a["usage"] or {}).get("completion_tokens"),
        "evidence_gold_region": any(
            retrieval_eval.matches(e, g, "region") for e in a["evidence"] for g in q["gold"]
        ),
    }
    if answerable and answered:
        row["gold_cited_region"] = _gold_cited(a, q["gold"], "region")
        row["gold_cited_page"] = _gold_cited(a, q["gold"], "page")
    if answerable and facts:
        hits = [fact_present(a["answer_text"] or "", f) for f in facts]
        row["key_facts_hit"] = hits
        row["key_facts_ok"] = answered and all(hits)
    if not answerable and q.get("false_premise"):
        row["false_premise"] = True
        corrected = (
            answered and bool(facts) and all(fact_present(a["answer_text"] or "", f) for f in facts)
        )
        row["false_premise_ok"] = a["status"] == "insufficient_evidence" or corrected
    return row


def _rate(rows, num, den=None) -> dict | None:
    den = den or (lambda r: True)
    pool = [r for r in rows if den(r)]
    if not pool:
        return None
    k = sum(1 for r in pool if num(r))
    return {"n": len(pool), "k": k, "rate": round(k / len(pool), 4)}


def _ratio(rows, num_key, den_key) -> dict | None:
    num = sum(r.get(num_key) or 0 for r in rows)
    den = sum(r.get(den_key) or 0 for r in rows)
    return {"num": num, "den": den, "rate": round(num / den, 4) if den else None}


def _dist(values: list) -> dict | None:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    return {"n": len(vals), "median": statistics.median(vals), "max": vals[-1],
            "sum": sum(vals)}  # fmt: skip


def aggregate(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"] and not r.get("false_premise")]
    premise = [r for r in rows if r.get("false_premise")]
    fresh = [r for r in rows if not r["cache_hit"]]
    with_cites = [r for r in rows if r["citations"]]
    return {
        "n": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "citation_validity": {
            "first_request": _ratio(rows, "valid_first", "citations_first"),
            "final": _ratio(rows, "valid", "citations"),
            "answers_all_valid_first": _rate(
                [r for r in rows if r["citations_first"]],
                lambda r: r["valid_first"] == r["citations_first"],
            ),
            "answers_all_valid_final": _rate(with_cites, lambda r: r["valid"] == r["citations"]),
            "repaired": sum(r["repaired"] for r in rows),
        },
        "gold_cited_region": _rate(
            ans, lambda r: r.get("gold_cited_region"), lambda r: "gold_cited_region" in r
        ),
        "gold_cited_page": _rate(
            ans, lambda r: r.get("gold_cited_page"), lambda r: "gold_cited_page" in r
        ),
        "gold_in_evidence_region": _rate(ans, lambda r: r["evidence_gold_region"]),
        "key_fact_accuracy": _rate(
            ans, lambda r: r.get("key_facts_ok"), lambda r: "key_facts_ok" in r
        ),
        "abstention_unanswerable": _rate(una, lambda r: r["status"] == "insufficient_evidence"),
        "false_premise_handled": _rate(premise, lambda r: r["false_premise_ok"]),
        "false_abstention_answerable": _rate(ans, lambda r: r["status"] == "insufficient_evidence"),
        "quote_verified": _ratio(rows, "quotes_verified", "quotes"),
        "numbers_supported": _ratio(rows, "numbers_supported", "claims_with_numbers"),
        "latency_ms": _dist([r["latency_ms"] for r in fresh]),
        "prompt_tokens": _dist([r["prompt_tokens"] for r in fresh]),
        "completion_tokens": _dist([r["completion_tokens"] for r in fresh]),
        "http_attempts": sum(r["attempts"] for r in fresh),
        "cache_hits": len(rows) - len(fresh),
    }


def run(
    conn,
    store,
    embedder,
    settings,
    provider,
    dataset: Path,
    *,
    out_root: Path,
    limit: int | None = None,
    kinds: list[str] | None = None,
    images: bool = True,
    allow_held_out: bool = False,
    writer=None,
) -> Path:
    from figurefootnote.answer.service import ask

    items, digest = retrieval_eval.load_dataset(dataset, allow_held_out=allow_held_out)
    if kinds:
        items = [q for q in items if q["gold"] and q["gold"][0].get("kind") in kinds]
    if limit:
        items = items[:limit]
    budget = CallBudget(settings.answer_max_calls_per_run, settings.answer_max_cost_per_run)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    base = f"{stamp}-answers{'' if images else '-noimages'}"
    out_root.mkdir(parents=True, exist_ok=True)
    out, n = out_root / base, 1
    while True:
        try:
            out.mkdir(exist_ok=False)
            break
        except FileExistsError:  # two runs in the same second
            n += 1
            out = out_root / f"{base}-{n}"

    rows = []
    t0 = time.monotonic()
    for q in items:
        docs = (q.get("scope") or {}).get("documents")
        a = ask(conn, store, embedder, settings, provider, q["question"], documents=docs,
                source="eval", budget=budget, images=images, use_cache=True,
                writer=writer)  # fmt: skip
        rows.append(score(q, a))
    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["gold_kind"]].append(r)
    first_pinned = {}
    for r in rows:  # pinned versions as used (documents in scope of any question)
        a = conn.execute("SELECT pinned FROM answers WHERE id = %s", (r["answer_id"],)).fetchone()
        first_pinned.update(a["pinned"] or {})
    from figurefootnote.answer.service import answer_settings

    metrics = {
        "dataset": str(dataset),
        "dataset_sha256": digest,
        "questions": len(items),
        "reviewed_questions": sum(1 for q in items if q.get("reviewed")),
        "splits": dict(sorted(Counter(q.get("split", "dev") for q in items).items())),
        "filters": {"limit": limit, "kinds": kinds},
        "provider": getattr(provider, "provider", None),
        "model": getattr(provider, "model", None),
        "prompt_version": getattr(provider, "prompt_version", None),
        "settings": answer_settings(
            settings,
            "hybrid",
            images,
            limits_for(
                settings, registry.profile_for(provider) if provider else None, images=images
            ),
        ),
        "pinned": first_pinned,
        "run": {
            "http_attempts": budget.calls,
            "cap": budget.max_calls,
            "seconds": round(time.monotonic() - t0, 1),
        },
        "overall": aggregate(rows),
        "by_kind": {k: aggregate(v) for k, v in sorted(by_kind.items())},
        "host": {"machine": platform.machine(), "python": platform.python_version()},
        "created_at": stamp,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    with (out / "per_question.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    (out / "report.md").write_text(render_report(metrics, rows))
    return out


def _fmt(x) -> str:
    if x is None:
        return "–"
    if isinstance(x, dict) and "rate" in x:
        if x["rate"] is None:
            return "–"
        n = x.get("n", x.get("den"))
        k = x.get("k", x.get("num"))
        return f"{x['rate']:.3f} ({k}/{n})"
    return str(x)


def render_report(m: dict, rows: list[dict]) -> str:
    o = m["overall"]
    lines = [
        f"# Answer eval {m['created_at']}",
        "",
        f"- dataset `{m['dataset']}` sha256 `{m['dataset_sha256'][:16]}…`, {m['questions']}"
        f" questions ({m['reviewed_questions']} reviewed)",
        f"- model `{m['provider']}/{m['model']}`, prompt `{m['prompt_version']}`,"
        f" settings `{json.dumps(m['settings'])}`",
        f"- run: {m['run']['http_attempts']} HTTP attempts (cap {m['run']['cap']}),"
        f" {o['cache_hits']} cache hits, {m['run']['seconds']} s",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| status | {', '.join(f'{k} {v}' for k, v in sorted(o['status'].items()))} |",
        f"| citation validity, first request | {_fmt(o['citation_validity']['first_request'])} |",
        f"| citation validity, final | {_fmt(o['citation_validity']['final'])} |",
        f"| answers with all citations valid (final) |"
        f" {_fmt(o['citation_validity']['answers_all_valid_final'])} |",
        f"| repaired | {o['citation_validity']['repaired']} |",
        f"| gold region cited (answered) | {_fmt(o['gold_cited_region'])} |",
        f"| gold page cited (answered) | {_fmt(o['gold_cited_page'])} |",
        f"| gold region in the evidence sent | {_fmt(o['gold_in_evidence_region'])} |",
        f"| key-fact accuracy | {_fmt(o['key_fact_accuracy'])} |",
        f"| abstention on unanswerables | {_fmt(o['abstention_unanswerable'])} |",
        f"| false premise handled (abstained or corrected) | {_fmt(o['false_premise_handled'])} |",
        f"| false abstention on answerables | {_fmt(o['false_abstention_answerable'])} |",
        f"| quotes verified | {_fmt(o['quote_verified'])} |",
        f"| claims with numbers supported | {_fmt(o['numbers_supported'])} |",
        f"| latency ms (median / max) | {_fmt((o['latency_ms'] or {}).get('median'))} /"
        f" {_fmt((o['latency_ms'] or {}).get('max'))} |",
        f"| prompt tokens (median / max / sum) | {_dist_str(o['prompt_tokens'])} |",
        f"| completion tokens (median / max / sum) | {_dist_str(o['completion_tokens'])} |",
        "",
        "## By gold kind",
        "",
        "| Kind | n | status | gold region cited | key facts | abstention (unans.) |",
        "|---|---|---|---|---|---|",
    ]
    for k, v in m["by_kind"].items():
        st = ", ".join(f"{s} {c}" for s, c in sorted(v["status"].items()))
        lines.append(
            f"| {k} | {v['n']} | {st} | {_fmt(v['gold_cited_region'])} |"
            f" {_fmt(v['key_fact_accuracy'])} | {_fmt(v['abstention_unanswerable'])} |"
        )
    lines += ["", "## Per question", "", "| id | kind | status | gold cited | key facts | answer |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        kf = (
            "–"
            if "key_facts_hit" not in r
            else "".join("✓" if h else "✗" for h in r["key_facts_hit"])
        )
        gc = {True: "✓", False: "✗"}.get(r.get("gold_cited_region"), "–")
        ans = (r["answer"] or "").replace("\n", " ").replace("|", "\\|")[:140]
        lines.append(f"| {r['id']} | {r['gold_kind']} | {r['status']} | {gc} | {kf} | {ans} |")
    return "\n".join(lines) + "\n"


def _dist_str(d: dict | None) -> str:
    return "–" if not d else f"{d['median']} / {d['max']} / {d['sum']}"
