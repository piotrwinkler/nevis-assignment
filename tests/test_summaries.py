"""Summaries through the real Anthropic SDK, with the HTTP layer replaced."""

import json
from uuid import uuid4

import anthropic
import httpx2
import pytest

from app import summaries
from app.dependencies import get_summarizer

CONTENT = "The pension pays 28,000 GBP a year. It starts at age 67. Lunch was served."


class FakeClaude:
    """Answers API requests with `reply`, which is (HTTP status, body) or an exception."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.reply: tuple[int, dict] | Exception = self.message("A pension statement.")

    @staticmethod
    def message(text: str, stop_reason: str = "end_turn") -> tuple[int, dict]:
        return 200, {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "x"},
                {"type": "text", "text": text},
            ],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        if isinstance(self.reply, Exception):
            raise self.reply
        status, body = self.reply
        return httpx2.Response(status, json=body)


@pytest.fixture
def claude(api, monkeypatch):
    fake = FakeClaude()
    client = anthropic.Anthropic(
        api_key="test",
        base_url="http://claude.test",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(fake.handle)),
    )
    monkeypatch.setattr(summaries, "MAX_RETRIES", 0)
    summarizer = summaries.ClaudeSummarizer(client, "claude-opus-5-6")
    api.app.dependency_overrides[get_summarizer] = lambda: summarizer
    yield fake
    api.app.dependency_overrides.clear()


@pytest.fixture
def summary_url(add_client, add_document):
    return f"/documents/{add_document(add_client(), 'Pension', CONTENT)}/summary"


def test_without_a_key_the_summary_is_extractive(api, summary_url):
    body = api.get(summary_url).json()
    assert body["source"] == "extractive"
    assert body["model"] is None
    assert "28,000 GBP" in body["summary"]


def test_claude_summary_is_returned_and_stored(api, claude, summary_url):
    first = api.get(summary_url)
    assert first.status_code == 200
    assert first.json()["summary"] == "A pension statement."
    assert first.json()["source"] == "llm"
    assert first.json()["model"] == "claude-opus-5-6"
    assert api.get(summary_url).json() == first.json()
    assert len(claude.requests) == 1
    assert CONTENT in claude.requests[0]["messages"][0]["content"]


@pytest.mark.parametrize(
    "failure",
    [
        (500, {"type": "error", "error": {"type": "api_error", "message": "x"}}),
        (401, {"type": "error", "error": {"type": "authentication_error", "message": "x"}}),
        (429, {"type": "error", "error": {"type": "rate_limit_error", "message": "x"}}),
        httpx2.ReadTimeout("slow"),
        httpx2.ConnectError("down"),
        FakeClaude.message("I cannot", stop_reason="refusal"),
        FakeClaude.message("The pension pa", stop_reason="max_tokens"),
        FakeClaude.message("  "),
    ],
    ids=["500", "401", "429", "timeout", "offline", "refusal", "truncated", "empty"],
)
def test_failure_falls_back_and_is_retried_next_time(api, claude, summary_url, failure):
    claude.reply = failure
    response = api.get(summary_url)
    assert response.status_code == 200
    assert response.json()["source"] == "extractive"

    claude.reply = FakeClaude.message("Better now.")
    assert api.get(summary_url).json()["summary"] == "Better now."


def test_client_data_stays_out_of_the_logs(api, claude, summary_url, caplog):
    message = f"invalid content: {CONTENT}"
    error = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    claude.reply = (400, error)
    api.get(summary_url)
    assert "HTTP 400" in caplog.text
    assert "pension" not in caplog.text


def test_summary_of_unknown_document(api):
    assert api.get(f"/documents/{uuid4()}/summary").status_code == 404
