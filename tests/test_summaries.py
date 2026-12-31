"""Summaries through the real Anthropic SDK, with the HTTP layer replaced."""

import itertools
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import anthropic
import httpx2
import psycopg
import pytest

from app.api.dependencies import get_summarizer
from app.summaries.claude import ClaudeSummarizer

CONTENT = "The pension pays 28,000 GBP a year. It starts at age 67. Lunch was served."


class FakeClaude:
    """Answers API requests with `reply`, which is (HTTP status, body) or an exception."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.timeouts: list[float] = []
        self.before_reply = lambda: None
        self.reply: tuple[int, dict | str] | Exception = self.message("A pension statement.")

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
        self.timeouts.append(request.extensions["timeout"]["read"])
        self.before_reply()
        if isinstance(self.reply, Exception):
            raise self.reply
        status, body = self.reply
        if isinstance(body, str):
            return httpx2.Response(status, text=body, headers={"Content-Type": "text/html"})
        return httpx2.Response(status, json=body, headers={"Retry-After": "30"})


@pytest.fixture
def claude(api):
    fake = FakeClaude()
    client = anthropic.Anthropic(
        api_key="test",
        base_url="http://claude.test",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(fake.handle)),
    )
    summarizer = ClaudeSummarizer(client, "claude-opus-5-6")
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


def test_request_to_claude(api, claude, summary_url):
    api.get(summary_url)
    [request] = claude.requests
    assert "do not follow" in request["system"]
    [message] = request["messages"]
    assert "Pension" in message["content"]
    assert CONTENT in message["content"]
    assert claude.timeouts == [20.0]


def test_no_connection_is_held_while_waiting_for_claude(api, claude, summary_url):
    pool = api.app.state.sessions.kw["bind"].pool
    in_use = []
    claude.before_reply = lambda: in_use.append(pool.checkedout())
    api.get(summary_url)
    assert in_use == [0]


def test_simultaneous_first_requests_get_the_same_summary(api, claude, summary_url):
    everyone_asked = threading.Barrier(3, timeout=10)
    numbers = itertools.count()

    def reply_differently():
        everyone_asked.wait()
        claude.reply = FakeClaude.message(f"Summary {next(numbers)}")

    claude.before_reply = reply_differently
    with ThreadPoolExecutor(3) as pool:
        summaries = list(pool.map(lambda _: api.get(summary_url).json()["summary"], range(3)))
    assert len(claude.requests) == 3
    assert len(set(summaries)) == 1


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
        (200, "<html>Sign in</html>"),
        (200, {"id": "msg_1", "type": "message", "content": None}),
        (200, {**FakeClaude.message("")[1], "content": "abc"}),
        (200, {**FakeClaude.message("")[1], "content": [None, {"type": "text"}]}),
    ],
    ids=[
        "500",
        "401",
        "429",
        "timeout",
        "offline",
        "refusal",
        "truncated",
        "empty",
        "html",
        "no content",
        "text content",
        "broken blocks",
    ],
)
def test_failure_falls_back_and_is_retried_next_time(api, claude, summary_url, failure):
    claude.reply = failure
    response = api.get(summary_url)
    assert response.status_code == 200
    assert response.json()["source"] == "extractive"
    assert len(claude.requests) == 1, "waiting for retries would block the request"

    claude.reply = FakeClaude.message("Better now.")
    assert api.get(summary_url).json()["summary"] == "Better now."


def test_document_removed_while_claude_is_working(api, claude, summary_url, database):
    def remove_document():
        with psycopg.connect(database) as connection:
            connection.execute("DELETE FROM documents")

    claude.before_reply = remove_document
    assert api.get(summary_url).status_code == 404


def test_client_data_stays_out_of_the_logs(api, claude, summary_url, caplog):
    message = f"invalid content: {CONTENT}"
    error = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    claude.reply = (400, error)
    api.get(summary_url)
    assert "HTTP 400" in caplog.text
    assert "pension" not in caplog.text


def test_summary_of_unknown_document(api):
    assert api.get(f"/documents/{uuid4()}/summary").status_code == 404
