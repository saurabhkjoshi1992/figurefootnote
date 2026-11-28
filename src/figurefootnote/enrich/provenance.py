"""Value provenance for chart data: a value the model calls "printed" must be printed.

A "printed" point must carry its printed text (y_text); every number in y_text must
appear among the numbers printed inside the figure, and y must be one of them. The
figure's text is the parser's child texts (PDF text layer or OCR) and any element text
whose centre lies inside the figure.
A claimed "printed" value whose number cannot be found there is downgraded to
"estimated", and the point is marked `downgraded_from: printed`.
"""

from __future__ import annotations

import copy
import re

_NUM = re.compile(r"[-+−]?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    out = set()
    for m in _NUM.finditer(text or ""):
        tok = m.group().replace(",", "").replace("−", "-")
        try:
            out.add(round(float(tok), 9))
        except ValueError:
            continue
    return out


def verify_chart(output: dict, printed_texts: list[str]) -> tuple[dict, dict]:
    """Return (output with verified value_status, counts)."""
    out = copy.deepcopy(output)
    printed = set().union(*(numbers_in(t) for t in printed_texts)) if printed_texts else set()
    stats = {"printed_claimed": 0, "printed_verified": 0, "downgraded": 0}
    for series in (out.get("chart") or {}).get("series") or []:
        for p in series.get("points") or []:
            if p.get("value_status") != "printed":
                continue
            stats["printed_claimed"] += 1
            # A printed value must come with its printed text (y_text). Every number in
            # y_text must be printed in the figure, and y (if given) must be one of them,
            # so neither "2019: 45" (tick 2019 printed) nor a bare y equal to an axis tick
            # passes.
            in_text = numbers_in(p.get("y_text") or "")
            ok = bool(in_text) and in_text <= printed
            if ok and p.get("y") is not None:
                ok = round(float(p["y"]), 9) in in_text
            if ok:
                stats["printed_verified"] += 1
            else:
                p["value_status"] = "estimated" if p.get("y") is not None else "unknown"
                p["downgraded_from"] = "printed"
                stats["downgraded"] += 1
    out["provenance"] = stats
    return out, stats
