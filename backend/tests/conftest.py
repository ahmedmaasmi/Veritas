import pytest

from app.config import Settings
from app.pipeline import Veritas


@pytest.fixture(autouse=True)
def offline_model(monkeypatch):
    """Tests always use the mock model, whatever backend/.env says."""
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setenv("LLM_JUDGE", "0")


@pytest.fixture
def settings(tmp_path):
    return Settings(trace_path=tmp_path / "traces.jsonl", report_path=tmp_path / "report.json")


@pytest.fixture
def veritas(settings):
    return Veritas(settings)
