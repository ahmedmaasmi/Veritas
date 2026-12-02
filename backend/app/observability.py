"""Per-request JSONL traces and Prometheus-format counters."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any


class TraceStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests = 0
        self.refusals = 0
        self.blocks = 0
        self.retries = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.latency_ms_total = 0.0

    def record(self, *, refused: bool, blocked: bool, retried: bool, input_tokens: int, output_tokens: int, latency_ms: float) -> None:
        with self._lock:
            self.requests += 1
            self.refusals += int(refused)
            self.blocks += int(blocked)
            self.retries += int(retried)
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.latency_ms_total += latency_ms

    def render(self) -> str:
        with self._lock:
            avg = self.latency_ms_total / self.requests if self.requests else 0.0
            rows = [
                ("veritas_requests_total", "counter", "Questions answered or refused", self.requests),
                ("veritas_refusals_total", "counter", "Requests that ended in a refusal", self.refusals),
                ("veritas_blocked_total", "counter", "Requests blocked by the input guard", self.blocks),
                ("veritas_retries_total", "counter", "Requests where the verifier asked for a rewrite", self.retries),
                ("veritas_input_tokens_total", "counter", "Model input tokens", self.input_tokens),
                ("veritas_output_tokens_total", "counter", "Model output tokens", self.output_tokens),
                ("veritas_latency_ms_avg", "gauge", "Average request latency in milliseconds", round(avg, 2)),
            ]
        out = []
        for name, kind, help_text, value in rows:
            out += [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}", f"{name} {value}"]
        return "\n".join(out) + "\n"
