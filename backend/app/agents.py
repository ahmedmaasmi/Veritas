"""The eight graph nodes. Each reads the shared state and returns only the keys it changes."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from . import guardrails
from .config import Settings
from .graph import END
from .llm import LLM, SYSTEM_ANSWER, SYSTEM_JUDGE, SYSTEM_PLAN, LLMError, answer_prompt
from .retrieval import HybridIndex
from .verify import MARKER_RE, decide, split_claims, strip_markers, verify_answer

REFUSALS = {
    "blocked": "I can't help with that request. It was blocked by Veritas's safety checks.",
    "invalid_input": "Please ask a question of up to 600 characters.",
    "out_of_scope": "I can't find that in the policy documents I have, so I won't guess. Please check with the policy owner.",
    "unverifiable": "I found related policy text but could not verify an answer against it, so I won't guess.",
    "model_error": "Veritas could not complete this request. Please try again later.",
}


@dataclass
class Context:
    settings: Settings
    index: HybridIndex
    llm: LLM


def _add_usage(usage: dict[str, int], result: Any) -> dict[str, int]:
    return {
        "input_tokens": usage.get("input_tokens", 0) + result.input_tokens,
        "output_tokens": usage.get("output_tokens", 0) + result.output_tokens,
        "llm_calls": usage.get("llm_calls", 0) + 1,
    }


def _retrieval_question(cleaned: str) -> str:
    """Drop clauses that only carried redacted PII so they don't dilute retrieval."""
    if "[REDACTED_" not in cleaned:
        return cleaned
    clauses = [c.strip() for c in re.split(r"(?<=[,;.?!])\s+", cleaned)]
    kept = [c for c in clauses if "[REDACTED_" not in c]
    text = " ".join(kept) if kept else re.sub(r"\[REDACTED_\w+\]", "", cleaned)
    return text.strip(" ,;") or cleaned


def make_nodes(ctx: Context) -> dict[str, Any]:
    s = ctx.settings

    def input_guard(state):
        check = guardrails.check_input(state["question"], s.max_question_chars)
        update = {"cleaned_question": check.cleaned, "flags": state.get("flags", []) + check.flags, "blocked": check.blocked}
        if check.blocked:
            update["refusal_reason"] = "blocked" if check.reason == "prompt_injection" else "invalid_input"
            update["note"] = f"blocked: {check.reason}"
        else:
            update["retrieval_question"] = _retrieval_question(check.cleaned)
            update["note"] = "passed" + (f", redacted {len(check.flags)} PII item(s)" if check.flags else "")
        return update

    def planner(state):
        q = state["retrieval_question"]
        try:
            res = ctx.llm.complete("plan", SYSTEM_PLAN, q, {"question": q})
            subs = res.data.get("sub_questions") or [q]
            usage = _add_usage(state.get("usage", {}), res)
        except LLMError:
            subs, usage = [q], state.get("usage", {})
        subs = subs[:4]
        return {"sub_questions": subs, "usage": usage, "note": f"{len(subs)} sub-question(s)"}

    def retriever(state):
        subs = state["sub_questions"]
        results = [ctx.index.search(sq, s.top_k) for sq in subs]
        seen: dict[str, dict] = {}
        retrieved = []
        for rank in range(s.top_k):
            for sq, res in zip(subs, results):
                if rank < len(res.hits):
                    h = res.hits[rank]
                    retrieved.append({"sub_question": sq, "rank": rank + 1, "chunk_id": h.chunk.id, "doc_id": h.chunk.doc_id,
                                      "score": round(h.score, 5), "cosine": round(h.cosine, 4)})
                    if h.chunk.id not in seen:
                        seen[h.chunk.id] = {"chunk": h.chunk}
        flags = list(state.get("flags", []))
        evidence = []
        for i, item in enumerate(seen.values(), start=1):
            c = item["chunk"]
            text, dropped = guardrails.filter_retrieved(c.text)
            if dropped and "retrieved_instruction_stripped" not in flags:
                flags.append("retrieved_instruction_stripped")
            evidence.append({"n": i, "chunk_id": c.id, "doc_id": c.doc_id, "title": c.title, "section": c.section,
                             "text": text, "dropped": dropped})
        coverage = min(r.coverage for r in results)
        confidence = min(r.confidence for r in results)
        update = {"evidence": evidence, "retrieved": retrieved, "coverage": round(coverage, 4),
                  "confidence": round(confidence, 4), "flags": flags,
                  "note": f"{len(evidence)} chunks, coverage {coverage:.2f}, confidence {confidence:.2f}"}
        if coverage < s.min_coverage or confidence < s.min_confidence:
            update["refusal_reason"] = "out_of_scope"
        return update

    def answerer(state):
        payload = {"question": state["cleaned_question"], "sub_questions": state["sub_questions"],
                   "evidence": state["evidence"], "feedback": state.get("feedback", [])}
        try:
            res = ctx.llm.complete("answer", SYSTEM_ANSWER, answer_prompt(payload), payload)
        except LLMError as exc:
            return {"refusal_reason": "model_error", "note": str(exc)}
        answer = res.text.strip()
        n = state.get("revisions", 0)
        return {"answer": answer, "usage": _add_usage(state.get("usage", {}), res),
                "note": "draft" if not state.get("feedback") else f"rewrite {n}"}

    def verifier(state):
        answer = state.get("answer", "")
        # The title and section count as support too: "the data protection assessment" is backed by a
        # passage from the data protection training policy even if the body only says "the assessment".
        evidence = {e["n"]: f"{e['title']}. {e['section']}. {e['text']}" for e in state["evidence"]}
        claims = [] if answer.upper().startswith("INSUFFICIENT") else verify_answer(answer, evidence)
        usage = state.get("usage", {})
        if s.llm_judge and ctx.llm.name != "mock":
            for c in claims:
                if not c.supported:
                    continue
                passage = " ".join(evidence[n] for n in c.citations)
                try:
                    res = ctx.llm.complete("judge", SYSTEM_JUDGE, f"Passage: {passage}\n\nSentence: {c.sentence}",
                                           {"sentence": c.sentence, "passage": passage})
                    usage = _add_usage(usage, res)
                    if not res.data.get("supported", True):
                        c.supported, c.reason = False, "LLM judge: not supported"
                except LLMError:
                    pass
        revisions = state.get("revisions", 0)
        verdict = decide(claims, revisions, s.max_revisions)
        update = {"claims": [c.to_dict() for c in claims], "verdict": verdict, "usage": usage,
                  "note": f"{verdict}: {sum(c.supported for c in claims)}/{len(claims)} sentences supported"}
        if verdict == "retry":
            update["revisions"] = revisions + 1
            update["feedback"] = [f"{c.sentence} ({c.reason})" for c in claims if not c.supported]
        elif verdict == "fail":
            update["refusal_reason"] = "unverifiable"
        return update

    def output_guard(state):
        claims = state["claims"]
        if state["verdict"] == "partial":
            sentences = [s_ for s_, c in zip(split_claims(state["answer"]), claims) if c["supported"]]
        else:
            sentences = split_claims(state["answer"])
        by_n = {e["n"]: e for e in state["evidence"]}
        order: list[int] = []
        for sent in sentences:
            for n in MARKER_RE.findall(sent):
                if int(n) in by_n and int(n) not in order:
                    order.append(int(n))
        renumber = {old: new for new, old in enumerate(order, start=1)}
        text = " ".join(sentences)
        text = MARKER_RE.sub(lambda m: f"[{renumber[int(m.group(1))]}]" if int(m.group(1)) in renumber else "", text)
        text, out_flags = guardrails.check_output(text)
        citations = [{"marker": renumber[n], "doc_id": by_n[n]["doc_id"], "title": by_n[n]["title"],
                      "section": by_n[n]["section"], "chunk_id": by_n[n]["chunk_id"], "passage": by_n[n]["text"]} for n in order]
        cited_sentences = sum(1 for c in claims if c["citations"])
        return {"final": {"answer": text, "citations": citations,
                          "citation_coverage": cited_sentences / len(claims) if claims else 0.0},
                "flags": state.get("flags", []) + out_flags, "note": f"{len(citations)} citation(s)"}

    def refuse(state):
        reason = state.get("refusal_reason", "out_of_scope")
        return {"final": {"answer": REFUSALS[reason], "citations": [], "citation_coverage": 0.0},
                "note": reason}

    def finalize(state):
        refused = "refusal_reason" in state
        claims = state.get("claims", [])
        if refused:
            trust = {"score": 0.0, "label": "abstained", "faithfulness": None}
        else:
            faith = sum(c["supported"] for c in claims) / len(claims) if claims else 0.0
            score = 0.40 * faith + 0.35 * state.get("confidence", 0.0) + 0.25 * state["final"]["citation_coverage"]
            if state.get("verdict") == "partial":
                score -= 0.20
            if state.get("revisions", 0) > 0:
                score -= 0.10
            score = max(0.0, min(1.0, score))
            label = "high" if score >= 0.80 else "medium" if score >= 0.55 else "low"
            trust = {"score": round(score, 3), "label": label, "faithfulness": round(faith, 3)}
        latency = (time.perf_counter() - state["started"]) * 1000
        return {"trust": trust, "latency_ms": round(latency, 2), "note": trust["label"]}

    return {
        "input_guard": input_guard, "planner": planner, "retriever": retriever, "answerer": answerer,
        "verifier": verifier, "output_guard": output_guard, "refuse": refuse, "finalize": finalize,
    }


ROUTES = {
    "input_guard": lambda st: "refuse" if st.get("blocked") else "planner",
    "planner": lambda st: "retriever",
    "retriever": lambda st: "refuse" if st.get("refusal_reason") else "answerer",
    "answerer": lambda st: "refuse" if st.get("refusal_reason") else "verifier",
    "verifier": lambda st: {"pass": "output_guard", "partial": "output_guard", "retry": "answerer"}.get(st.get("verdict"), "refuse"),
    "output_guard": lambda st: "finalize",
    "refuse": lambda st: "finalize",
    "finalize": lambda st: END,
}

__all__ = ["Context", "make_nodes", "ROUTES", "REFUSALS", "strip_markers"]
