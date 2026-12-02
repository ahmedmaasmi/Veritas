"""Claim verification: every sentence must cite a passage that supports its words and numbers."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .text import content_words, numbers, split_sentences

MARKER_RE = re.compile(r"\[(\d+)\]")
WORD_SUPPORT = 0.8


@dataclass
class ClaimResult:
    sentence: str
    citations: list[int]
    supported: bool
    word_support: float
    missing_numbers: list[str]
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def strip_markers(text: str) -> str:
    return re.sub(r"\s*\[\d+\]", "", text).strip()


def split_claims(answer: str) -> list[str]:
    # Keep a trailing marker attached to its sentence: "... 3 days [1]." or "... 3 days. [1]"
    text = re.sub(r"\.\s*(\[\d+\](?:\s*\[\d+\])*)", r" \1.", answer.strip())
    return [s for s in split_sentences(text) if strip_markers(s)]


def check_claim(sentence: str, evidence: dict[int, str]) -> ClaimResult:
    cites = [int(n) for n in MARKER_RE.findall(sentence)]
    plain = strip_markers(sentence)
    valid = [n for n in cites if n in evidence]
    if not cites:
        return ClaimResult(plain, cites, False, 0.0, [], "no citation")
    if not valid:
        return ClaimResult(plain, cites, False, 0.0, [], "citation points to no evidence")
    passage = " ".join(evidence[n] for n in valid)
    words = content_words(plain)
    passage_words = set(content_words(passage))
    support = sum(w in passage_words for w in words) / len(words) if words else 1.0
    missing = sorted(numbers(plain) - numbers(passage))
    if missing:
        return ClaimResult(plain, valid, False, support, missing, f"numbers not in source: {', '.join(missing)}")
    if support < WORD_SUPPORT:
        return ClaimResult(plain, valid, False, support, [], f"only {support:.0%} of words found in source")
    return ClaimResult(plain, valid, True, support, [], "supported")


def verify_answer(answer: str, evidence: dict[int, str]) -> list[ClaimResult]:
    return [check_claim(s, evidence) for s in split_claims(answer)]


def decide(results: list[ClaimResult], revisions: int, max_revisions: int) -> str:
    """pass | retry | partial | fail"""
    if not results:
        return "fail"
    supported = sum(r.supported for r in results)
    if supported == len(results):
        return "pass"
    if revisions < max_revisions:
        return "retry"
    return "partial" if supported else "fail"
