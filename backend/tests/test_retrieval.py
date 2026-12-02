import pytest

from app.config import get_settings
from app.retrieval import BM25, HybridIndex, load_corpus
from app.text import numbers, stem


@pytest.fixture(scope="module")
def index():
    return HybridIndex(load_corpus(get_settings().corpus_dir))


def test_corpus_chunks_by_section(index):
    assert 30 <= len(index.chunks) <= 45
    assert len({c.doc_id for c in index.chunks}) == 9
    assert all(c.section and c.text for c in index.chunks)


@pytest.mark.parametrize("question,doc", [
    ("How quickly must a customer complaint be acknowledged?", "complaints-policy"),
    ("How long are call recordings kept?", "data-retention-policy"),
    ("Who do I report suspicious activity to?", "fraud-and-aml-policy"),
    ("Are USB sticks allowed on work laptops?", "remote-working-security"),
    ("How long does a patient wait for their records?", "patient-records-access"),
    ("When must a serious incident be investigated?", "incident-reporting"),
    ("What temperature is the medicine fridge kept at?", "medication-handling"),
    ("What is the pass mark for data protection training?", "staff-data-protection-training"),
    ("Must AI output be reviewed by a human?", "ai-usage-policy"),
    ("How long is CCTV footage kept?", "data-retention-policy"),
])
def test_right_document_ranks_first(index, question, doc):
    assert index.search(question, 4).hits[0].chunk.doc_id == doc


def test_off_topic_question_has_low_confidence(index):
    r = index.search("What is the savings account interest rate?", 4)
    assert r.coverage < 0.5  # the gate refuses on low coverage OR low confidence


def test_bm25_prefers_matching_document():
    bm = BM25([["cat", "sat"], ["dog", "ran"], ["cat", "cat", "purr"]])
    s = bm.scores(["cat"])
    assert s[1] == 0 and s[2] > s[0] > 0


def test_stem_and_numbers():
    assert stem("reported") == stem("reporting") == stem("reports")
    assert numbers("cash over £10,000 within 24 hours, 2°C to 8°C") == {"10000", "24", "2", "8"}
