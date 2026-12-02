import json

import pytest

from app.config import Settings
from app.llm import LLMError, OpenRouterLLM, make_llm


class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append(json)
        return self.responses.pop(0)


def tool_reply(name, args, usage=(100, 20)):
    return FakeResponse(200, {
        "choices": [{"message": {"content": None, "tool_calls": [
            {"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}],
        "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]},
    })


@pytest.fixture
def or_settings():
    return Settings(llm_provider="openrouter", openrouter_api_key="test-key", llm_model="vendor/model:free")


EVIDENCE = {"question": "q", "sub_questions": ["q"], "evidence": [
    {"n": 1, "title": "T", "section": "S", "text": "Every complaint must be acknowledged within 3 business days."}]}


def test_answer_tool_becomes_cited_text(or_settings):
    session = FakeSession([tool_reply("submit_answer", {"sentences": [
        {"text": "Complaints must be acknowledged within 3 business days [1].", "evidence": 1}]})])
    llm = OpenRouterLLM(or_settings, session=session)
    res = llm.complete("answer", "sys", "prompt", EVIDENCE)
    assert res.text == "Complaints must be acknowledged within 3 business days [1]."
    assert (res.input_tokens, res.output_tokens) == (100, 20)
    body = session.calls[0]
    assert body["model"] == "vendor/model:free" and body["tool_choice"] == "required"
    assert body["tools"][0]["function"]["name"] == "submit_answer"


def test_empty_answer_means_insufficient(or_settings):
    llm = OpenRouterLLM(or_settings, session=FakeSession([tool_reply("submit_answer", {"sentences": []})]))
    assert llm.complete("answer", "s", "p", EVIDENCE).text == "INSUFFICIENT"


def test_plan_and_judge(or_settings):
    llm = OpenRouterLLM(or_settings, session=FakeSession([
        tool_reply("submit_sub_questions", {"sub_questions": ["A?", "B?"]}),
        tool_reply("submit_judgement", {"supported": False}),
    ]))
    assert llm.complete("plan", "s", "p", {"question": "A and B?"}).data["sub_questions"] == ["A?", "B?"]
    assert llm.complete("judge", "s", "p", {}).data["supported"] is False


def test_retries_rate_limit_then_succeeds(or_settings, monkeypatch):
    monkeypatch.setattr("app.llm.time.sleep", lambda s: None)
    session = FakeSession([FakeResponse(429, headers={"retry-after": "1"}), FakeResponse(503),
                           tool_reply("submit_judgement", {"supported": True})])
    assert OpenRouterLLM(or_settings, session=session).complete("judge", "s", "p", {}).data["supported"]
    assert len(session.calls) == 3


def test_client_errors_are_not_retried(or_settings):
    session = FakeSession([FakeResponse(401)])
    with pytest.raises(LLMError, match="401"):
        OpenRouterLLM(or_settings, session=session).complete("plan", "s", "p", {"question": "q"})
    assert len(session.calls) == 1


def test_missing_key_is_an_error():
    with pytest.raises(LLMError):
        make_llm(Settings(llm_provider="openrouter", openrouter_api_key=""))
