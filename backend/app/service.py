"""Handlers shared by the API and the eval harness."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from .pipeline import Veritas


@lru_cache
def get_veritas() -> Veritas:
    return Veritas()


def health(v: Veritas) -> dict[str, Any]:
    return {"status": "ok", "model": v.llm.name, "orchestrator": v.orchestrator,
            "chunks": len(v.chunks), "documents": len({c.doc_id for c in v.chunks})}


def documents(v: Veritas) -> list[dict[str, Any]]:
    docs: dict[str, dict[str, Any]] = {}
    for c in v.chunks:
        d = docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": c.title, "sections": []})
        if c.section not in d["sections"]:
            d["sections"].append(c.section)
    return list(docs.values())


def run_evals(v: Veritas) -> dict[str, Any]:
    from evals.run import run_suite  # evals/ sits beside app/

    return run_suite(v, write=True)
