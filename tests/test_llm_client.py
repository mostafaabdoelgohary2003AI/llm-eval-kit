import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import llm_client as client_module
from src.llm_client import OpenAICompatibleLLM


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _payload(content="ok", usage=None):
    body = {"choices": [{"message": {"content": content}}]}
    if usage is not None:
        body["usage"] = usage
    return json.dumps(body).encode("utf-8")


def test_requires_api_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key is required"):
        OpenAICompatibleLLM()


def test_records_usage_latency_and_calls(monkeypatch):
    def fake_urlopen(request, timeout):
        return FakeResponse(_payload("hello", {"prompt_tokens": 30, "completion_tokens": 12}))

    monkeypatch.setattr(client_module.urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleLLM(model="m", api_key="k")
    assert client.complete("sys", "user") == "hello"
    stats = client.stats()
    assert stats["calls"] == 1
    assert stats["total_tokens"] == 42
    assert stats["prompt_tokens"] == 30
    assert len(stats["latencies_ms"]) == 1
    assert stats["retries"] == 0


def test_missing_usage_block_is_tolerated(monkeypatch):
    monkeypatch.setattr(client_module.urllib.request, "urlopen",
                        lambda request, timeout: FakeResponse(_payload("hi")))
    client = OpenAICompatibleLLM(model="m", api_key="k")
    client.complete("s", "u")
    assert client.stats()["total_tokens"] == 0


def test_retries_are_counted(monkeypatch):
    attempts = {"n": 0}

    def fake_urlopen(request, timeout):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)
        return FakeResponse(_payload("ok"))

    monkeypatch.setattr(client_module.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(client_module.time, "sleep", lambda *_: None)
    client = OpenAICompatibleLLM(model="m", api_key="k")
    assert client.complete("s", "u") == "ok"
    assert client.stats()["retries"] == 1


def test_client_errors_are_not_retried(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 400, "bad request", {}, None)

    monkeypatch.setattr(client_module.urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleLLM(model="m", api_key="k")
    with pytest.raises(urllib.error.HTTPError):
        client.complete("s", "u")
    assert client.stats()["retries"] == 1


def test_network_errors_give_up_after_four_attempts(monkeypatch):
    def fake_urlopen(request, timeout):
        raise TimeoutError("slow")

    monkeypatch.setattr(client_module.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(client_module.time, "sleep", lambda *_: None)
    client = OpenAICompatibleLLM(model="m", api_key="k")
    with pytest.raises(TimeoutError):
        client.complete("s", "u")
    assert client.stats()["retries"] == 4
