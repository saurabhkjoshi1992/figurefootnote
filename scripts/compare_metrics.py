"""Compare two eval metrics.json files on the measured quantities only (not timings,
token counts, run ids or versions). Exit 1 and print the differences if any differ.

    uv run python scripts/compare_metrics.py REFERENCE.json CANDIDATE.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ANSWER_KEYS = ("n", "status", "citation_validity", "gold_cited_region", "gold_cited_page",
               "gold_in_evidence_region", "key_fact_accuracy", "abstention_unanswerable",
               "false_abstention_answerable", "quote_verified", "numbers_supported")  # fmt: skip


def measured(m: dict) -> dict:
    if "modes" in m:  # retrieval eval
        return {mode: {k: v for k, v in agg.items() if k != "seconds"}
                for mode, agg in m["modes"].items()}  # fmt: skip
    pick = lambda agg: {k: agg.get(k) for k in ANSWER_KEYS}  # noqa: E731
    return {"questions": m["questions"], "overall": pick(m["overall"]),
            "by_kind": {k: pick(v) for k, v in m["by_kind"].items()}}  # fmt: skip


def diff(a, b, path="") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff(a.get(k), b.get(k), f"{path}.{k}" if path else str(k))
        return out
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def main(ref: str, cand: str) -> int:
    load = lambda f: json.loads(Path(f).read_text())  # noqa: E731
    d = diff(measured(load(ref)), measured(load(cand)))
    for line in d:
        print(line)
    print("identical" if not d else f"{len(d)} difference(s)")
    return 1 if d else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
