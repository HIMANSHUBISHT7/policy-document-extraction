from __future__ import annotations

import json
import sys
import types
from types import SimpleNamespace

from src.extraction.llm_client import LLMClient


class DummyChoice(SimpleNamespace):
    pass


class DummyResponse(SimpleNamespace):
    pass


def _build_response(content: str):
    return DummyResponse(
        id="resp-123",
        choices=[DummyChoice(message=SimpleNamespace(content=content), finish_reason="stop")],
    )


class FakeOpenAIClient:
    def __init__(self, api_key: str, base_url: str):
        self.api_key = api_key
        self.base_url = base_url
        self.create_kwargs = None
        self.chat = SimpleNamespace(completions=self)

    def create(self, *args, **kwargs):
        self.create_kwargs = kwargs
        return _build_response('{"document": {}}')


def test_provider_preference_is_added_to_extra_body(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "google/gemma-4-26b-a4b-it:free")
    monkeypatch.setenv("LLM_PROVIDER_PREFERENCE", "Google AI Studio")

    fake_client = FakeOpenAIClient("test-key", "https://openrouter.ai/api/v1")
    fake_openai = types.SimpleNamespace(OpenAI=lambda api_key, base_url: fake_client)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    client = LLMClient()
    client.extract_json("sys", "usr")

    assert client.provider_preference == "Google AI Studio"
    assert client.__dict__["provider_preference"] == "Google AI Studio"

    assert fake_client.create_kwargs is not None
    assert fake_client.create_kwargs["extra_body"] == {
        "provider": {
            "order": ["Google AI Studio"],
            "allow_fallbacks": False,
        }
    }


def test_no_provider_preference_does_not_send_extra_body(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER_PREFERENCE", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "google/gemma-4-26b-a4b-it:free")

    fake_client = FakeOpenAIClient("test-key", "https://openrouter.ai/api/v1")
    fake_openai = types.SimpleNamespace(OpenAI=lambda api_key, base_url: fake_client)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    client = LLMClient()
    client.extract_json("sys", "usr")

    assert client.provider_preference is None
    assert fake_client.create_kwargs is not None
    assert "extra_body" not in fake_client.create_kwargs


def test_extract_json_uses_bounded_max_tokens_default(monkeypatch):
    monkeypatch.delenv("LLM_MAX_TOKENS", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4.1-mini")

    fake_client = FakeOpenAIClient("test-key", "https://openrouter.ai/api/v1")
    fake_openai = types.SimpleNamespace(OpenAI=lambda api_key, base_url: fake_client)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    client = LLMClient()
    client.extract_json("sys", "usr")

    assert fake_client.create_kwargs is not None
    assert fake_client.create_kwargs["max_tokens"] == 7500
    assert fake_client.create_kwargs["max_tokens"] != 8192


def test_extract_json_uses_llm_max_tokens_env_override(monkeypatch):
    monkeypatch.setenv("LLM_MAX_TOKENS", "4096")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4.1-mini")

    fake_client = FakeOpenAIClient("test-key", "https://openrouter.ai/api/v1")
    fake_openai = types.SimpleNamespace(OpenAI=lambda api_key, base_url: fake_client)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    client = LLMClient()
    client.extract_json("sys", "usr")

    assert fake_client.create_kwargs is not None
    assert fake_client.create_kwargs["max_tokens"] == 4096


def test_extract_json_persists_raw_response(monkeypatch, tmp_path):
    import sys

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "google/gemma-4-26b-a4b-it:free")

    fake_client = FakeOpenAIClient("test-key", "https://openrouter.ai/api/v1")
    fake_openai = types.SimpleNamespace(OpenAI=lambda api_key, base_url: fake_client)
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    client = LLMClient(intermediate_dir=tmp_path)
    client.extract_json("sys", "usr", document_name="Sample Policy.pdf")

    raw_path = tmp_path / "raw_llm_responses.json"
    assert raw_path.exists()

    data = json.loads(raw_path.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["document_name"] == "Sample Policy.pdf"
    assert data[0]["response_diagnostics"]["choices_length"] == 1
    assert data[0]["raw_response"]["id"] == "resp-123"
