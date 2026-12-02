"""Tokenising, light stemming and sentence splitting."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had
    has have having he her here hers herself him himself his how i if in into is it its itself just
    me more most my myself no nor not now of off on once only or other our ours ourselves out over own
    same she should so some such than that the their theirs them themselves then there these they this
    those through to too under until up very was we were what when where which while who whom why will
    with would you your yours yourself yourselves must may also much many what's how's whats
    tell please know need needs long quickly soon""".split()
)

# Words that describe the shape of a question rather than its topic; ignored for coverage.
QUESTION_WORDS = frozenset(
    """how long many much quickly soon what which when who where why does do is are must should can
    take takes get kept keep""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9£$%°]+(?:[.,][0-9]+)*", re.I)
_NUMBER_RE = re.compile(r"(?<![\w.])[£$]?\d[\d,]*(?:\.\d+)?")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def stem(word: str) -> str:
    """A tiny suffix-stripping stemmer: enough to match 'reports'/'reported'/'reporting'."""
    w = word.lower()
    if len(w) <= 3 or w[0].isdigit():
        return w
    for suffix, repl in (
        ("ational", "ate"), ("ization", "ize"), ("iveness", "ive"), ("fulness", "ful"),
        ("ments", "ment"), ("ings", ""), ("ing", ""), ("edly", ""), ("ies", "y"),
        ("ied", "y"), ("ed", ""), ("es", ""), ("s", ""), ("ly", ""),
    ):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[: len(w) - len(suffix)] + repl
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


_PERCENT_RE = re.compile(r"(\d)\s*(?:%|per\s?cent\b)", re.I)


def tokenize(text: str) -> list[str]:
    text = _PERCENT_RE.sub(r"\1 percent", text)  # "80%", "80 %" and "80 per cent" all read the same
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def content_words(text: str) -> list[str]:
    """Stemmed tokens with stopwords removed."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS]


def topical_words(text: str) -> list[str]:
    """Content words that carry the topic of a question (used for coverage)."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS and t not in QUESTION_WORDS]


def numbers(text: str) -> set[str]:
    """Numbers in a text, normalised (commas, currency stripped)."""
    out = set()
    for m in _NUMBER_RE.findall(text):
        n = m.lstrip("£$").replace(",", "")
        if n.endswith("."):
            n = n[:-1]
        if n:
            out.add(n)
    return out


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]
