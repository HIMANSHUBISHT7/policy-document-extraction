from __future__ import annotations

from types import SimpleNamespace

from src.extraction.llm_client import LLMClient


class DummyChoice(SimpleNamespace):
    pass


class DummyResponse(SimpleNamespace):
    pass


def _build_response(choices, error=None, provider=None, usage=None):
    return DummyResponse(
        id="resp-123",
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        object="chat.completion",
        created=1234567890,
        choices=choices,
        usage=usage,
        provider=provider,
        error=error,
    )


def _build_choice(message=None, finish_reason="stop"):
    return DummyChoice(message=message, finish_reason=finish_reason)


def _build_message(content):
    return SimpleNamespace(content=content)


def _build_error(code="invalid_request", type="provider_error", message="No choices returned"):
    return SimpleNamespace(code=code, type=type, message=message, detail="sensitive detail not included")


def test_zero_choice_response_includes_safe_diagnostics():
    client = LLMClient(model="google/gemma-4-26b-a4b-it:free", base_url="https://openrouter.ai/api/v1", api_key="test-key")
    response = _build_response([], provider="openrouter", usage=SimpleNamespace(prompt_tokens=10, completion_tokens=0, total_tokens=10))

    try:
        client._extract_text_content(response, "google/gemma-4-26b-a4b-it:free")
        raise AssertionError("Expected RuntimeError for zero-choice response")
    except RuntimeError as exc:
        message = str(exc)
        assert "LLM returned no choices" in message
        assert "diagnostics=" in message
        assert "model='nvidia/nemotron-3-ultra-550b-a55b:free'" in message or "nvidia/nemotron-3-ultra-550b-a55b:free" in message
        assert "'response_id': 'resp-123'" in message
        assert "'choices_length': 0" in message or "choices_length" in message
        assert "'provider': 'openrouter'" in message or "openrouter" in message
        assert "prompt_tokens" in message
        assert "completion_tokens" in message
        assert "total_tokens" in message


def test_zero_choice_diagnostics_do_not_expose_secret_fields():
    client = LLMClient(model="google/gemma-4-26b-a4b-it:free", base_url="https://openrouter.ai/api/v1", api_key="test-key")
    error = _build_error(code="invalid_request", type="provider_error", message="No choices returned")
    response = _build_response([], error=error, provider="openrouter")

    try:
        client._extract_text_content(response, "google/gemma-4-26b-a4b-it:free")
        raise AssertionError("Expected RuntimeError for zero-choice response")
    except RuntimeError as exc:
        message = str(exc)
        assert "super-secret" not in message
        assert "provider_error" in message
        assert "code='invalid_request'" in message or "invalid_request" in message
        assert "message='No choices returned'" in message or "No choices returned" in message
        assert "detail" not in message
