"""Model providers (vision + text). All use the standard library HTTP client so
the core has no SDK dependency; swap in official SDKs if you prefer."""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request

VISION_PROMPT = """You are a food-recognition module for an Indian nutrition app.
Look at the meal photo and return ONLY JSON with this shape:
{
  "items": [
    {
      "name": "common English or Indian dish name, e.g. 'dal tadka', 'roti'",
      "count": <integer for countable items like roti, idli, samosa, egg; else null>,
      "container": "katori | bowl | large_bowl | glass | cup | plate",
      "fill_fraction": <0-1 how full the container is, null if on plate>,
      "area_fraction": <0-1 fraction of the plate area covered, only if served directly on the plate>,
      "oil_level": "low | typical | high (visible oil sheen / tadka / fried)",
      "confidence": <0-1>
    }
  ],
  "reference": {
    "type": "coin_inr_10 | coin_inr_5 | credit_card | standard_plate | quarter_plate | none",
    "size_ratio_to_plate": <reference object size / plate diameter, null if none>
  },
  "notes": "short notes on anything hidden or ambiguous"
}
Do NOT estimate calories or nutrients. List each distinct food separately."""


RETRY_WAITS = (2, 5, 10)  # seconds between tries when a model is busy


def _error_reason(exc: urllib.error.HTTPError) -> tuple[str, bool]:
    """The provider's own message, and whether the account is out of quota."""
    try:
        err = json.loads(exc.read().decode())["error"]
        raw = (err.get("metadata") or {}).get("raw")
        reason = raw if isinstance(raw, str) and raw else err.get("message")
        return str(reason or exc.reason)[:300], err.get("type") == "insufficient_quota"
    except Exception:  # body missing or not in the usual shape
        return str(exc.reason), False


def _post_json(url: str, payload: dict, headers: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    for wait in (*RETRY_WAITS, None):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            reason, out_of_quota = _error_reason(exc)
            if wait is None or out_of_quota or exc.code not in (429, 502, 503):
                raise RuntimeError(f"HTTP {exc.code}: {reason}") from exc
        time.sleep(wait)


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"model did not return JSON: {text[:200]}")
    return json.loads(m.group(0))


# ---------------------------------------------------------------- Gemini
class GeminiProvider:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.environ["GEMINI_API_KEY"]
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    def _url(self):
        return f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"

    def _generate(self, parts: list, json_mode: bool) -> str:
        body = {"contents": [{"parts": parts}]}
        if json_mode:
            body["generationConfig"] = {"responseMimeType": "application/json", "temperature": 0.1}
        out = _post_json(self._url(), body, {})
        return out["candidates"][0]["content"]["parts"][0]["text"]

    def detect(self, image: bytes, mime: str = "image/jpeg") -> dict:
        parts = [{"text": VISION_PROMPT},
                 {"inline_data": {"mime_type": mime, "data": base64.b64encode(image).decode()}}]
        return _extract_json(self._generate(parts, json_mode=True))

    def complete(self, prompt: str) -> str:
        return self._generate([{"text": prompt}], json_mode=False)

    def direct_nutrition(self, image: bytes, mime: str = "image/jpeg") -> dict:
        """Baseline for research: ask the model for nutrients directly (no RAG)."""
        parts = [{"text": DIRECT_PROMPT},
                 {"inline_data": {"mime_type": mime, "data": base64.b64encode(image).decode()}}]
        return _extract_json(self._generate(parts, json_mode=True))


# ---------------------------------------------------------------- OpenAI
class OpenAIProvider:
    url = "https://api.openai.com/v1/chat/completions"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.environ["OPENAI_API_KEY"]
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    def _model_fields(self) -> dict:
        return {"model": self.model}

    def _chat(self, content, json_mode: bool) -> str:
        body = {**self._model_fields(), "temperature": 0.1,
                "messages": [{"role": "user", "content": content}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        out = _post_json(self.url, body,
                         {"Authorization": f"Bearer {self.api_key}"})
        return out["choices"][0]["message"]["content"]

    def _img(self, image: bytes, mime: str):
        return {"type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{base64.b64encode(image).decode()}"}}

    def detect(self, image: bytes, mime: str = "image/jpeg") -> dict:
        return _extract_json(self._chat([{"type": "text", "text": VISION_PROMPT}, self._img(image, mime)], True))

    def complete(self, prompt: str) -> str:
        return self._chat(prompt, False)

    def direct_nutrition(self, image: bytes, mime: str = "image/jpeg") -> dict:
        return _extract_json(self._chat([{"type": "text", "text": DIRECT_PROMPT}, self._img(image, mime)], True))


# ---------------------------------------------------------------- OpenRouter
class OpenRouterProvider(OpenAIProvider):
    """OpenAI-compatible gateway to many models (https://openrouter.ai/models)."""
    url = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        super().__init__(api_key or os.environ["OPENROUTER_API_KEY"],
                         model or os.getenv("OPENROUTER_MODEL", "google/gemini-3.8-flash"))

    def _model_fields(self) -> dict:
        """A comma-separated OPENROUTER_MODEL is a fallback list: if one model is
        overloaded (common for `:free` ones), OpenRouter tries the next."""
        models = [m.strip() for m in self.model.split(",") if m.strip()]
        return {"models": models} if len(models) > 1 else {"model": self.model}


# ---------------------------------------------------------------- Mock
class MockProvider:
    """Deterministic provider for tests, demos and offline development.
    Returns a fixed North-Indian thali unless `fixture` is supplied."""

    DEFAULT = {
        "items": [
            {"name": "chapathi", "count": 2, "oil_level": "typical", "confidence": 0.93},
            {"name": "dal", "container": "katori", "fill_fraction": 0.8, "oil_level": "high", "confidence": 0.88},
            {"name": "white rice", "area_fraction": 0.18, "oil_level": "low", "confidence": 0.9},
            {"name": "aloo gobhi", "area_fraction": 0.12, "oil_level": "typical", "confidence": 0.8},
            {"name": "dahi", "container": "katori", "fill_fraction": 0.6, "confidence": 0.85},
            {"name": "dragonfruit smoothie bowl", "container": "bowl", "fill_fraction": 0.5, "confidence": 0.3},
        ],
        "reference": {"type": "coin_inr_10", "size_ratio_to_plate": 0.1},
        "notes": "mock detection",
    }

    def __init__(self, fixture: dict | None = None):
        self.fixture = fixture or self.DEFAULT

    def detect(self, image: bytes, mime: str = "image/jpeg") -> dict:
        return json.loads(json.dumps(self.fixture))

    def complete(self, prompt: str) -> str:
        return ""  # empty -> pipeline uses its deterministic template explanation

    def direct_nutrition(self, image: bytes, mime: str = "image/jpeg") -> dict:
        return {"total": {"kcal": 820, "protein_g": 24, "carbs_g": 120, "fat_g": 26}}


DIRECT_PROMPT = """Estimate the total nutrition of this meal photo. Return ONLY JSON:
{"items":[{"name":"...","grams":0,"kcal":0}],"total":{"kcal":0,"protein_g":0,"carbs_g":0,"fat_g":0}}"""


def get_provider(name: str):
    name = (name or "mock").lower()
    if name == "gemini":
        return GeminiProvider()
    if name == "openai":
        return OpenAIProvider()
    if name == "openrouter":
        return OpenRouterProvider()
    return MockProvider()
