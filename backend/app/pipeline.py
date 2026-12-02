"""Wires the nodes into a graph, runs a question through it and records the trace."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any

from .agents import REFUSALS, ROUTES, Context, make_nodes
from .config import Settings, get_settings
from .graph import Graph, LangGraphRunner, StepLimitExceeded
from .llm import LLM, make_llm
from .observability import Metrics, TraceStore
from .retrieval import HybridIndex, load_corpus, make_embedder


def build_graph(ctx: Context) -> Graph:
    graph = Graph(entry="input_guard")
    for name, fn in make_nodes(ctx).items():
        graph.add_node(name, fn)
    for name, router in ROUTES.items():
        graph.add_router(name, router)
    return graph


class Veritas:
    def __init__(self, settings: Settings | None = None, llm: LLM | None = None, index: HybridIndex | None = None):
        self.settings = settings or get_settings()
        self.chunks = load_corpus(self.settings.corpus_dir) if index is None else index.chunks
        self.index = index or HybridIndex(self.chunks, make_embedder(self.settings.embedder))
        self.llm = llm or make_llm(self.settings)
        self.ctx = Context(self.settings, self.index, self.llm)
        self.graph = build_graph(self.ctx)
        self.runner = LangGraphRunner(self.graph) if self.settings.use_langgraph else self.graph
        self.traces = TraceStore(self.settings.trace_path)
        self.metrics = Metrics()

    @property
    def orchestrator(self) -> str:
        return "langgraph" if self.settings.use_langgraph else "builtin"

    def ask(self, question: str, *, record: bool = True) -> dict[str, Any]:
        request_id = uuid.uuid4().hex[:12]
        state: dict[str, Any] = {"question": question, "flags": [], "trace": [], "revisions": 0,
                                 "usage": {"input_tokens": 0, "output_tokens": 0, "llm_calls": 0},
                                 "started": time.perf_counter()}
        try:
            state = self.runner.run(state, self.settings.max_steps)
        except StepLimitExceeded:
            state.update({"refusal_reason": "model_error", "flags": state.get("flags", []) + ["step_limit"],
                          "final": {"answer": REFUSALS["model_error"], "citations": [], "citation_coverage": 0.0},
                          "trust": {"score": 0.0, "label": "abstained", "faithfulness": None},
                          "latency_ms": round((time.perf_counter() - state["started"]) * 1000, 2)})

        refused = "refusal_reason" in state
        response = {
            "id": request_id,
            "question": state.get("cleaned_question", ""),
            "answer": state["final"]["answer"],
            "status": "refused" if refused else "answered",
            "refusal_reason": state.get("refusal_reason"),
            "citations": state["final"]["citations"],
            "trust": state["trust"],
            "flags": state.get("flags", []),
            "verdict": state.get("verdict"),
            "revisions": state.get("revisions", 0),
            "sub_questions": state.get("sub_questions", []),
            "retrieval": {"coverage": state.get("coverage"), "confidence": state.get("confidence"),
                          "chunks": state.get("retrieved", [])},
            "claims": state.get("claims", []),
            "trace": state.get("trace", []),
            "usage": {**state["usage"], "latency_ms": state.get("latency_ms", 0.0), "model": self.llm.name},
        }
        if record:
            self.metrics.record(refused=refused, blocked=state.get("refusal_reason") == "blocked",
                                retried=state.get("revisions", 0) > 0,
                                input_tokens=state["usage"]["input_tokens"], output_tokens=state["usage"]["output_tokens"],
                                latency_ms=response["usage"]["latency_ms"])
            self.traces.append({
                "id": request_id, "time": datetime.now(timezone.utc).isoformat(),
                "question": response["question"],  # cleaned: PII already redacted
                "nodes": response["trace"], "flags": response["flags"], "verdict": response["verdict"],
                "status": response["status"], "trust": response["trust"], "usage": response["usage"],
            })
        return response
