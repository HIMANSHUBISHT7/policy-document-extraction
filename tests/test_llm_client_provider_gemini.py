from __future__ import annotations

import sys
import types
from types import SimpleNamespace

from src.extraction.llm_client import LLMClient


class FakeModels:
    def __init__(self, parent):
        self.parent = parent

    def generate_content(self, *args, **kwargs):
        self.parent.create_kwargs = kwargs
        return SimpleNamespace(id="g-resp-1", text='{"document": {}}')


class FakeGenaiClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.create_kwargs = None
        self.models = FakeModels(self)


def test_gemini_provider_uses_genai_and_requests_json(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash")

    fake_client = FakeGenaiClient("gem-key")
    fake_genai = types.SimpleNamespace(
        Client=lambda api_key: fake_client,
        types=types.SimpleNamespace(GenerateContentConfig=lambda **kwargs: kwargs),
    )
    fake_google = types.SimpleNamespace(genai=fake_genai)
    monkeypatch.setitem(sys.modules, "google", fake_google)

    client = LLMClient()
    result = client.extract_json("system-prompt", "user-prompt")

    assert isinstance(result, dict)
    assert result == {"document": {}}

    assert fake_client.create_kwargs is not None
    # config was created via GenerateContentConfig mock
    assert fake_client.create_kwargs["config"]["response_mime_type"] == "application/json"
    assert fake_client.create_kwargs["model"] == "gemini-3.5-flash"

    # contents should be a single text block containing both prompts
    contents = fake_client.create_kwargs["contents"]
    assert isinstance(contents, str)
    assert "system-prompt" in contents
    assert "user-prompt" in contents
