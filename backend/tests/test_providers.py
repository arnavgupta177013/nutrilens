"""Provider request shapes. The HTTP call is stubbed, so no network or keys are needed."""
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import providers  # noqa: E402

DETECTION = {"items": [{"name": "dosa", "count": 1}], "reference": {"type": "none"}, "notes": ""}


@pytest.fixture
def sent(monkeypatch):
    """Capture outgoing requests and answer in the chat-completions format."""
    calls = []

    def fake_post(url, payload, headers, timeout=60):
        calls.append({"url": url, "payload": payload, "headers": headers})
        return {"choices": [{"message": {"content": json.dumps(DETECTION)}}]}

    monkeypatch.setattr(providers, "_post_json", fake_post)
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    return calls


def test_openrouter_sends_photo_to_openrouter_with_its_own_key(sent):
    detection = providers.get_provider("openrouter").detect(b"img", "image/png")
    assert detection == DETECTION
    assert sent[0]["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert sent[0]["headers"]["Authorization"] == "Bearer router-test"
    image = sent[0]["payload"]["messages"][0]["content"][1]["image_url"]["url"]
    assert image.startswith("data:image/png;base64,")


def test_openrouter_model_comes_from_its_own_setting(sent, monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", "google/some-model")
    providers.get_provider("openrouter").complete("hi")
    assert sent[0]["payload"]["model"] == "google/some-model"


def test_openai_still_uses_openai_endpoint_and_key(sent):
    providers.get_provider("openai").complete("hi")
    assert sent[0]["url"] == "https://api.openai.com/v1/chat/completions"
    assert sent[0]["headers"]["Authorization"] == "Bearer openai-test"


def test_openrouter_model_list_is_sent_as_fallbacks(sent, monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", "a/one:free, b/two:free")
    providers.get_provider("openrouter").complete("hi")
    assert sent[0]["payload"]["models"] == ["a/one:free", "b/two:free"]
    assert "model" not in sent[0]["payload"]


# ---- errors and retries (the real _post_json, with urlopen stubbed)
def _http_error(code, error):
    body = io.BytesIO(json.dumps({"error": error}).encode())
    return urllib.error.HTTPError("https://x.test", code, "Reason", {}, body)


@pytest.fixture
def replies(monkeypatch):
    """Queue of replies for urlopen; waits are recorded instead of slept."""
    queue, waits = [], []

    def fake_urlopen(req, timeout=None):
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(providers.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(providers.time, "sleep", waits.append)
    queue_and_waits = type("Replies", (), {"queue": queue, "waits": waits})
    return queue_and_waits


def test_busy_model_is_retried_until_it_answers(replies):
    replies.queue += [_http_error(503, {"message": "busy"}), _http_error(429, {"message": "busy"}), {"ok": True}]
    assert providers._post_json("https://x.test", {}, {}) == {"ok": True}
    assert len(replies.waits) == 2


def test_error_shows_the_providers_own_reason(replies):
    replies.queue += [_http_error(402, {"message": "Provider returned error", "metadata": {"raw": "add credits"}})]
    with pytest.raises(RuntimeError, match="402.*add credits"):
        providers._post_json("https://x.test", {}, {})
    assert replies.waits == []


def test_exhausted_quota_is_not_retried(replies):
    replies.queue += [_http_error(429, {"type": "insufficient_quota", "message": "no credits remaining"})]
    with pytest.raises(RuntimeError, match="no credits remaining"):
        providers._post_json("https://x.test", {}, {})
    assert replies.waits == []
