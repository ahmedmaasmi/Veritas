"""Corpus loading, chunking, BM25, vector similarity and reciprocal rank fusion."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import content_words, split_sentences, topical_words

CHUNK_WORDS = 120


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str
    text: str

    @property
    def indexed_text(self) -> str:
        return f"{self.title}. {self.section}. {self.text}"


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    cosine: float


@dataclass
class RetrievalResult:
    hits: list[Hit]
    coverage: float
    best_cosine: float
    confidence: float
    missing_terms: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- loading


def _split_long(text: str, limit: int = CHUNK_WORDS) -> list[str]:
    parts, current, count = [], [], 0
    for sent in split_sentences(text):
        n = len(sent.split())
        if current and count + n > limit:
            parts.append(" ".join(current))
            current, count = [], 0
        current.append(sent)
        count += n
    if current:
        parts.append(" ".join(current))
    return parts


def load_corpus(corpus_dir: Path) -> list[Chunk]:
    """One chunk per `##` section, split further at ~120 words on sentence boundaries."""
    chunks: list[Chunk] = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        doc_id = path.stem
        title_match = re.search(r"^#\s+(.+)$", raw, re.M)
        title = title_match.group(1).strip() if title_match else doc_id
        sections = re.split(r"^##\s+", raw, flags=re.M)[1:]
        if not sections:  # no ## headings: treat the whole file as one section
            body = re.sub(r"^#\s+.+$", "", raw, flags=re.M)
            sections = [f"Overview\n{body}"]
        for s_idx, block in enumerate(sections):
            heading, _, body = block.partition("\n")
            for p_idx, part in enumerate(_split_long(body)):
                chunks.append(
                    Chunk(
                        id=f"{doc_id}#{s_idx}.{p_idx}",
                        doc_id=doc_id,
                        title=title,
                        section=heading.strip(),
                        text=part,
                    )
                )
    return chunks


# ---------------------------------------------------------------- scorers


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avgdl = sum(self.lengths) / max(1, len(docs))
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for i, (tf, dl) in enumerate(zip(self.docs, self.lengths)):
            s = 0.0
            for t in query:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> None: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Unigram + bigram TF-IDF vectors over stemmed content words, L2-normalised."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            tokenizer=content_words, lowercase=False, token_pattern=None,
            ngram_range=(1, 2), sublinear_tf=True,
        )

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray()


class SentenceTransformerEmbedder:
    """Real embeddings; needs `pip install sentence-transformers`."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))


def make_embedder(name: str) -> Embedder:
    return SentenceTransformerEmbedder() if name == "sentence-transformers" else TfidfEmbedder()


# ---------------------------------------------------------------- index


class HybridIndex:
    RRF_K = 60
    COSINE_SCALE = 0.35

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None):
        if not chunks:
            raise ValueError("corpus is empty")
        self.chunks = chunks
        texts = [c.indexed_text for c in chunks]
        self.tokens = [content_words(t) for t in texts]
        self.vocab = set().union(*map(set, self.tokens))
        self.bm25 = BM25(self.tokens)
        self.embedder = embedder or TfidfEmbedder()
        self.embedder.fit(texts)
        self.vectors = self._normalise(self.embedder.encode(texts))

    @staticmethod
    def _normalise(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return m / norms

    def search(self, query: str, k: int = 4) -> RetrievalResult:
        q_tokens = content_words(query)
        bm = self.bm25.scores(q_tokens)
        qv = self._normalise(self.embedder.encode([query]))[0]
        cos = self.vectors @ qv

        bm_order = [i for i in np.argsort(-bm, kind="stable") if bm[i] > 0]
        vec_order = [i for i in np.argsort(-cos, kind="stable") if cos[i] > 0]
        bm_rank = {int(i): r + 1 for r, i in enumerate(bm_order)}
        vec_rank = {int(i): r + 1 for r, i in enumerate(vec_order)}

        fused: dict[int, float] = {}
        for ranks in (bm_rank, vec_rank):
            for i, r in ranks.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.RRF_K + r)
        top = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        hits = [Hit(self.chunks[i], fused[i], bm_rank.get(i), vec_rank.get(i), float(cos[i])) for i in top]

        coverage, missing = self.coverage(query, hits)
        best_cos = max((h.cosine for h in hits), default=0.0)
        confidence = 0.6 * coverage + 0.4 * min(1.0, best_cos / self.COSINE_SCALE)
        return RetrievalResult(hits, coverage, best_cos, confidence, missing)

    def coverage(self, query: str, hits: list[Hit]) -> tuple[float, list[str]]:
        """IDF-weighted share of the question's topical words found in the retrieved chunks.

        Weighting by IDF stops common words ("credit union", "days") from making an off-topic
        question look covered; a word the corpus has never seen gets the highest weight.
        """
        terms = list(dict.fromkeys(topical_words(query)))
        if not terms:
            return 0.0, []
        found: set[str] = set()
        for h in hits:
            found.update(content_words(h.chunk.indexed_text))
        unseen_idf = math.log(1 + (len(self.chunks) + 0.5) / 0.5)
        weight = {t: self.bm25.idf.get(t, unseen_idf) for t in terms}
        missing = [t for t in terms if t not in found]
        total = sum(weight.values())
        return (total - sum(weight[t] for t in missing)) / total, missing
