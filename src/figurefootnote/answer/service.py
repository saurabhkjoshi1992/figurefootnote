"""Ask a question: retrieve → pack → call the provider → validate → (repair) → store.

    ask(conn, store, embedder, settings, provider, question, documents=, collection=,
        source="cli", budget=None, images=True, use_cache=False, write_conn=None) -> answer

Status precedence (no provider call is made for the first three):
  no_evidence      retrieval returned nothing in scope
  policy_blocked   no answer provider configured, local-only mode, or no key
  (eval cache hit) a completed eval answer with the same key is returned, not re-asked
  budget_exceeded  the run's call cap was hit before a usable output
  provider_error   transport error, refusal, or schema-invalid output twice
  citation_failed  hard citation errors remain after the one repair request
  answered / answered_with_warnings / insufficient_evidence

A question makes at most FF_ANSWER_MAX_LOGICAL_CALLS logical requests (the answer and one
repair); each may use several HTTP attempts, all counted against the run's CallBudget.
"""

from __future__ import annotations

import time
from dataclasses import replace

import psycopg

from figurefootnote.answer import repository
from figurefootnote.answer.contract import AnswerRequest, EvidenceItem, Repair
from figurefootnote.answer.package import Limits, content_view, evidence_package, limits_for
from figurefootnote.answer.validate import VALIDATOR_VERSION, validate
from figurefootnote.providers import policy, registry
from figurefootnote.providers.base import CallBudget, ProviderError, add_usage
from figurefootnote.storage import ObjectStore


class AnswerAborted(Exception):
    """The caller went away before the provider call; nothing was called or stored."""


def answer_settings(settings, mode: str, images: bool, limits: Limits | None = None) -> dict:
    """Everything besides the evidence that changes what the model is asked. The packing
    limits are the effective ones (settings tightened by the backend's profile)."""
    lim = limits or limits_for(settings, images=images)
    return {
        "mode": mode,
        "top_k": settings.answer_top_k,
        "images": lim.images,
        "image_max_px": lim.image_max_px,
        "reasoning_effort": settings.answer_reasoning_effort or None,
        "context_text_tokens": lim.text_tokens,
        "context_images": lim.max_images,
        "max_logical_calls": settings.answer_max_logical_calls,
        "validator": VALIDATOR_VERSION,  # a validator change re-asks rather than re-uses
    }


def _citations(validation: dict, items: list[EvidenceItem]) -> list[dict]:
    """One row per valid citation of the final output (invalid ones stay in validation)."""
    by_id = {it.id: (n, it) for n, it in enumerate(items)}
    rows = []
    for ci, claim in enumerate(validation["claims"]):
        for c in claim["citations"]:
            if not c["valid"]:
                continue
            n, it = by_id[c["marker"]]
            eids = it.meta["element_ids"]
            rows.append(
                {
                    "claim_ord": ci,
                    "marker": c["marker"],
                    "evidence_ord": n,
                    "element_id": eids[0] if eids else None,
                    "document_id": it.meta["document_id"],
                    "build_id": it.meta["build_id"],
                    "page_no": it.page_no,
                    "bbox": it.meta["bbox"],
                    "kind": it.kind,
                    "derived": c["derived"],
                    "quote": c["quote"],
                    "quote_verified": None
                    if c["quote_status"] == "none"
                    else c["quote_status"] != "unverified",
                    "numbers_supported": c.get("numbers_supported"),
                }
            )
    return rows


def ask(
    conn: psycopg.Connection,
    store: ObjectStore,
    embedder,
    settings,
    provider,
    question: str,
    *,
    documents=None,
    collection: str | None = None,
    mode: str = "hybrid",
    source: str = "cli",
    budget: CallBudget | None = None,
    images: bool = True,
    use_cache: bool = False,
    writer=None,
    abort=None,
) -> dict:
    """`writer`: a callable returning a context manager that yields a writable connection
    (the API's write pool); it is used only to store the answer, so no write connection is
    held during retrieval or the provider call. Default: `conn`.

    `abort`: a callable checked once, right before the first provider call (the API passes
    "the client disconnected"); if true, AnswerAborted is raised and nothing is stored."""
    t0 = time.monotonic()
    question = " ".join(question.replace("\x00", "").split())
    budget = budget or CallBudget(
        settings.answer_max_calls_per_run, settings.answer_max_cost_per_run
    )
    profile = registry.profile_for(provider) if provider is not None else None
    limits = limits_for(settings, profile, images=images)
    pkg = evidence_package(
        conn, store, embedder, settings, question, documents=documents,
        collection=collection, mode=mode, images=images, limits=limits,
    )  # fmt: skip
    a_settings = answer_settings(settings, mode, images, limits)
    record = {
        "question": question,
        "question_norm_sha256": repository.question_sha256(question),
        "scope": {
            "documents": sorted(documents) if documents else None,
            "collection": collection,
        },
        "mode": mode,
        "source": source,
        "pinned": {
            s["document_key"]: {
                "build_id": s["build_id"],
                "index_version_id": s["index_version_id"],
            }
            for s in pkg.scope
        },
        "evidence": pkg.record,
        # Content only (no database IDs), so a fresh install of the same library reuses
        # cached eval answers.
        "evidence_sha256": repository.json_sha256(content_view(pkg.record)),
        "provider": getattr(provider, "provider", "") or "",
        "model": getattr(provider, "model", "") or "",
        "prompt_version": getattr(provider, "prompt_version", "") or "",
        "answer_settings": a_settings,
        "answer_settings_sha256": repository.json_sha256(a_settings),
        "attempts": 0,
    }
    validation: dict = {"omitted": pkg.omitted, "retrieval_warnings": pkg.warnings,
                        "requests": []}  # fmt: skip
    if limits.images_withheld:  # a text-only backend: nothing image-based was packed
        validation["images_dropped"] = limits.images_withheld
    citations: list[dict] = []

    def finish(status: str, **kw) -> dict:
        record.update(status=status, validation=validation, **kw)
        record["latency_ms"] = int((time.monotonic() - t0) * 1000)
        if writer is None:
            aid = repository.insert(conn, record, citations)
            out = repository.get(conn, aid)
        else:
            with writer() as w:
                aid = repository.insert(w, record, citations)
                out = repository.get(w, aid)
        out["cache_hit"] = False
        return out

    if not pkg.items:
        return finish("no_evidence", error="retrieval returned no evidence in scope")
    if provider is None:
        return finish("policy_blocked", error="no FF_ANSWER_PROVIDER configured")
    # A cached eval answer needs no outbound call, so it is served before the policy check
    # (as cached figure descriptions are): a reproduction without keys still evaluates.
    if use_cache:
        hit = repository.find_cached(conn, {k: record[k] for k in repository.CACHE_KEY})
        if hit:
            hit["cache_hit"] = True
            return hit
    why = policy.blocked(settings, provider)
    if why:
        return finish("policy_blocked", error=why)

    items = pkg.items
    if not provider.supports_images and any(it.image for it in items):
        items = [replace(it, image=None) for it in items]
        validation["images_dropped"] = f"{provider.model} does not take images"
    req = AnswerRequest(question, items)
    if abort is not None and abort():
        raise AnswerAborted("the client went away before the provider call")
    usage: dict = {}
    costs: list[float] = []
    repair: Repair | None = None
    final = None

    def cost_total() -> float | None:
        return sum(costs) if costs else None

    for n in range(max(1, settings.answer_max_logical_calls)):
        last = n + 1 >= settings.answer_max_logical_calls
        try:
            res = provider.answer(req, budget, repair)
        except Exception as e:
            err = e if isinstance(e, ProviderError) else ProviderError("transport", repr(e)[:500])
            record["attempts"] += err.attempts
            add_usage(usage, err.usage)
            validation["requests"].append({"error": err.kind, "detail": str(err)[:500]})
            if err.kind == "invalid_output" and not last:
                repair = Repair("", [str(err)[:1000]])
                continue
            if final is not None:  # the repair failed: keep the first answer, unverified
                break
            status = "budget_exceeded" if err.kind == "budget" else "provider_error"
            return finish(status, error=f"{err.kind}: {err}"[:1000], usage=usage or None,
                          cost_estimate=cost_total())  # fmt: skip
        record["attempts"] += res.attempts
        add_usage(usage, res.usage)
        if res.cost_estimate is not None:
            costs.append(res.cost_estimate)
        if res.images_dropped and not validation.get("images_dropped"):
            # The model never saw the images: validate (and repair) as text-only.
            validation["images_dropped"] = "the model rejected image input; retried text-only"
            items = [replace(it, image=None) for it in items]
            req = AnswerRequest(question, items)
        v = validate(res.output, items)
        validation["requests"].append(
            {
                "status": v["status"],
                "hard_errors": v["hard_errors"],
                "warnings": v["warnings"],
                "counts": v["counts"],
            }
        )
        final = (res, v)
        if v["hard_errors"] and not last:
            repair = Repair(res.raw, v["hard_errors"])
            continue
        break

    if final is None:  # every request was schema-invalid
        return finish("provider_error", error="invalid_output: no schema-valid output",
                      usage=usage or None, cost_estimate=cost_total())  # fmt: skip
    res, v = final
    validation.update(v)
    validation["repaired"] = len(validation["requests"]) > 1
    citations.extend(_citations(v, items))
    errors = list(v["hard_errors"])
    if "error" in validation["requests"][-1]:
        errors.append(f"repair request failed: {validation['requests'][-1]['detail']}")
    return finish(
        v["status"],
        answer_text=res.output["answer"],
        output=res.output,
        model_reported=res.model_reported,
        usage=usage or None,
        cost_estimate=cost_total(),
        error="; ".join(errors)[:1000] or None,
    )
