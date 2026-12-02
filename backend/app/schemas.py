"""Request and response models (they also drive the OpenAPI page at /docs)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, examples=["How quickly must a customer complaint be acknowledged?"])


class Citation(BaseModel):
    marker: int
    doc_id: str
    title: str
    section: str
    chunk_id: str
    passage: str


class Trust(BaseModel):
    score: float
    label: Literal["high", "medium", "low", "abstained"]
    faithfulness: float | None


class RetrievedChunk(BaseModel):
    sub_question: str
    rank: int
    chunk_id: str
    doc_id: str
    score: float
    cosine: float


class Retrieval(BaseModel):
    coverage: float | None
    confidence: float | None
    chunks: list[RetrievedChunk]


class Claim(BaseModel):
    sentence: str
    citations: list[int]
    supported: bool
    word_support: float
    missing_numbers: list[str]
    reason: str


class TraceStep(BaseModel):
    node: str
    ms: float
    note: str | None = None


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    llm_calls: int
    latency_ms: float
    model: str


class AskResponse(BaseModel):
    id: str
    question: str
    answer: str
    status: Literal["answered", "refused"]
    refusal_reason: str | None
    citations: list[Citation]
    trust: Trust
    flags: list[str]
    verdict: Literal["pass", "retry", "partial", "fail"] | None
    revisions: int
    sub_questions: list[str]
    retrieval: Retrieval
    claims: list[Claim]
    trace: list[TraceStep]
    usage: Usage


class Health(BaseModel):
    status: Literal["ok"]
    model: str
    orchestrator: str
    chunks: int
    documents: int


class DocumentInfo(BaseModel):
    doc_id: str
    title: str
    sections: list[str]


class EvalReport(BaseModel):
    model_config = {"extra": "allow"}

    passed: bool
    summary: dict
    thresholds: dict
    metrics: dict
    cases: list[dict]
