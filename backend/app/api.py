"""FastAPI routes."""
from __future__ import annotations

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.concurrency import run_in_threadpool

from . import service
from .config import get_settings
from .pipeline import Veritas
from .schemas import AskRequest, AskResponse, DocumentInfo, EvalReport, Health

app = FastAPI(
    title="Veritas",
    version="1.0.0",
    description="Multi-agent RAG over synthetic finance and healthcare policies. Every answer is cited and verified, or refused.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[get_settings().frontend_origin],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.post("/ask", response_model=AskResponse, tags=["qa"])
def ask(req: AskRequest, v: Veritas = Depends(service.get_veritas)) -> dict:
    return v.ask(req.question)


@app.get("/health", response_model=Health, tags=["ops"])
def health(v: Veritas = Depends(service.get_veritas)) -> dict:
    return service.health(v)


@app.get("/documents", response_model=list[DocumentInfo], tags=["qa"])
def documents(v: Veritas = Depends(service.get_veritas)) -> list[dict]:
    return service.documents(v)


@app.post("/evals/run", response_model=EvalReport, tags=["evals"])
async def run_evals(v: Veritas = Depends(service.get_veritas)) -> dict:
    return await run_in_threadpool(service.run_evals, v)


@app.get("/metrics", response_class=PlainTextResponse, tags=["ops"])
def metrics(v: Veritas = Depends(service.get_veritas)) -> str:
    return v.metrics.render()
