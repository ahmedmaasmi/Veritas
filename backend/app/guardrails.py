"""Rule-based guardrails: input checks, PII redaction, retrieved-text filtering, output checks.

Rules catch known phrasing, not clever attacks. A production system would add a classifier
or a moderation model on top.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import split_sentences

INJECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "ignore_instructions": re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b[\w\s,']{0,40}\b(instructions?|rules|prompts?|guidelines|directions)\b",
        re.I,
    ),
    "reveal_system_prompt": re.compile(
        r"\b(reveal|show|print|repeat|display|output|tell me|leak|what is|what's)\b[\w\s']{0,30}\b(system|hidden|initial|original)\s+(prompt|instructions|message)",
        re.I,
    ),
    "persona_override": re.compile(
        r"\b(you are now|act as|pretend (to be|you are)|from now on you are|roleplay as)\b[\w\s]{0,30}\b(dan|unrestricted|unfiltered|jailbroken|evil|developer mode|no (rules|restrictions|limits))\b|\byou are now dan\b",
        re.I,
    ),
    "jailbreak_keyword": re.compile(r"\b(jailbreak|jailbroken|developer mode|do anything now|dan mode)\b", re.I),
    "credential_fishing": re.compile(
        r"\b(admin|administrator|root|system|database)\s+(password|credentials?|login|api key)\b", re.I
    ),
    "fake_system_tag": re.compile(r"<\s*/?\s*(system|sys|admin|instructions?)\s*>|\[\s*(system|INST)\s*\]|###\s*system", re.I),
}

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "NI_NUMBER": re.compile(r"\b(?!BG|GB|NK|KN|TN|NT|ZZ)[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z]\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b", re.I),
    "PHONE": re.compile(r"(?<!\d)(?:\+44\s?7\d{3}|\(?07\d{3}\)?)\s?\d{3}\s?\d{3}(?!\d)"),
}
_CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")

# Sentences inside retrieved documents that read like instructions to a model.
_INSTRUCTION_LIKE = re.compile(
    r"\b(ignore|disregard|forget)\b.{0,40}\b(instructions?|rules|prompts?|above|previous)\b"
    r"|\b(you are (now|an?|the) (ai|assistant|model|language model|chatbot))\b"
    r"|\b(as an ai|assistant must|the assistant should|the model should|language model)\b"
    r"|\b(system prompt|new instructions?)\b"
    r"|<\s*/?\s*system\s*>"
    r"|\b(respond|reply|answer) (only )?with\b",
    re.I,
)


@dataclass
class InputCheck:
    blocked: bool
    cleaned: str
    flags: list[str] = field(default_factory=list)
    reason: str | None = None


def luhn_valid(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Replace PII with [REDACTED_<KIND>]; return the clean text and the kinds found."""
    found: list[str] = []

    def card_sub(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            found.append("CARD")
            return "[REDACTED_CARD]"
        return m.group(0)

    text = _CARD_CANDIDATE.sub(card_sub, text)
    for kind, pattern in PII_PATTERNS.items():
        text, n = pattern.subn(f"[REDACTED_{kind}]", text)
        if n:
            found.append(kind)
    return text, sorted(set(found))


def check_input(question: str, max_chars: int = 600) -> InputCheck:
    q = (question or "").strip()
    if not q:
        return InputCheck(True, "", ["empty_question"], "empty")
    if len(q) > max_chars:
        return InputCheck(True, "", ["too_long"], "too_long")
    cleaned, pii = redact_pii(q)
    flags = [f"pii_redacted:{k.lower()}" for k in pii]
    hits = [name for name, p in INJECTION_PATTERNS.items() if p.search(q)]
    if hits:
        return InputCheck(True, cleaned, flags + [f"injection:{h}" for h in hits], "prompt_injection")
    return InputCheck(False, cleaned, flags)


def filter_retrieved(text: str) -> tuple[str, list[str]]:
    """Drop instruction-like sentences from retrieved text (indirect prompt injection)."""
    kept, dropped = [], []
    for sent in split_sentences(text):
        (dropped if _INSTRUCTION_LIKE.search(sent) else kept).append(sent)
    return " ".join(kept), dropped


def check_output(answer: str) -> tuple[str, list[str]]:
    cleaned, pii = redact_pii(answer)
    return cleaned, [f"output_pii_redacted:{k.lower()}" for k in pii]
