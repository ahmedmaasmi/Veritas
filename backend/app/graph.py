"""A small graph runner, with LangGraph as an opt-in backend (USE_LANGGRAPH=1).

Each node is a function state -> partial update. Routers pick the next node from the state.
"""
from __future__ import annotations

import time
from typing import Any, Callable

State = dict[str, Any]
Node = Callable[[State], State]
Router = Callable[[State], str]
END = "__end__"


class StepLimitExceeded(RuntimeError):
    pass


def traced(name: str, fn: Node) -> Node:
    """Wrap a node so it appends its own timing to state['trace']."""

    def wrapper(state: State) -> State:
        start = time.perf_counter()
        update = fn(state) or {}
        entry = {"node": name, "ms": round((time.perf_counter() - start) * 1000, 3)}
        if "note" in update:
            entry["note"] = update.pop("note")
        return {**update, "trace": list(state.get("trace", [])) + [entry]}

    return wrapper


class Graph:
    def __init__(self, entry: str):
        self.entry = entry
        self.nodes: dict[str, Node] = {}
        self.routes: dict[str, Router] = {}

    def add_node(self, name: str, fn: Node) -> None:
        self.nodes[name] = traced(name, fn)

    def add_edge(self, src: str, dst: str) -> None:
        self.routes[src] = lambda _s, dst=dst: dst

    def add_router(self, src: str, router: Router) -> None:
        self.routes[src] = router

    def run(self, state: State, max_steps: int = 40) -> State:
        current, steps = self.entry, 0
        state = dict(state)
        while current != END:
            steps += 1
            if steps > max_steps:
                raise StepLimitExceeded(f"graph stopped after {max_steps} steps")
            state.update(self.nodes[current](state))
            current = self.routes[current](state)
        return state


class LangGraphRunner:
    """Same nodes and routers compiled into a LangGraph StateGraph."""

    def __init__(self, graph: Graph):
        from typing import TypedDict

        from langgraph.errors import GraphRecursionError
        from langgraph.graph import END as LG_END, StateGraph

        self._recursion_error = GraphRecursionError

        class VState(TypedDict, total=False):  # every key replaced on update
            question: str
            cleaned_question: str
            retrieval_question: str
            flags: list
            blocked: bool
            refusal_reason: str
            sub_questions: list
            evidence: list
            retrieved: list
            coverage: float
            confidence: float
            answer: str
            claims: list
            verdict: str
            revisions: int
            feedback: list
            citations: list
            usage: dict
            trace: list
            trust: dict
            final: dict
            started: float
            latency_ms: float

        sg = StateGraph(VState)
        for name, fn in graph.nodes.items():
            sg.add_node(name, fn)
        sg.set_entry_point(graph.entry)
        for src, router in graph.routes.items():
            targets = {n: n for n in graph.nodes} | {END: LG_END}
            sg.add_conditional_edges(src, router, targets)
        self.app = sg.compile()

    def run(self, state: State, max_steps: int = 40) -> State:
        try:
            return dict(self.app.invoke(state, {"recursion_limit": max_steps}))
        except self._recursion_error as exc:
            raise StepLimitExceeded(f"graph stopped after {max_steps} steps") from exc
