from __future__ import annotations

import json
from types import SimpleNamespace

from src.extraction.llm_client import LLMClient


class DummyChoice(SimpleNamespace):
    pass


class DummyResponse(SimpleNamespace):
    pass


def _build_response(choices):
    return DummyResponse(id="resp-123", choices=choices)


def _build_choice(message=None, finish_reason="stop"):
    choice = DummyChoice(message=message, finish_reason=finish_reason)
    return choice


def _build_message(content):
    return SimpleNamespace(content=content)


def test_extract_json_accepts_valid_content(monkeypatch):
    client = LLMClient(model="openai/gpt-4.1-mini", base_url="https://openrouter.ai/api/v1", api_key="test-key")
    response = _build_response([_build_choice(message=_build_message('{"document": {}}'))])

    def fake_create(*args, **kwargs):
        return response

    class FakeOpenAI:
        def __init__(self, api_key: str, base_url: str):
            pass

        class chat:
            @staticmethod
            def completions():
                pass

    monkeypatch.setattr("src.extraction.llm_client.OpenAI", FakeOpenAI, raising=False)
    monkeypatch.setattr("src.extraction.llm_client.LLMClient._validate_configuration", lambda self: ("test-key", "https://openrouter.ai/api/v1", "openai/gpt-4.1-mini"))

    assert json.loads(client._extract_text_content(response, "openai/gpt-4.1-mini")) == {"document": {}}


def test_extract_json_rejects_empty_choices(monkeypatch):
    client = LLMClient(model="openai/gpt-4.1-mini", base_url="https://openrouter.ai/api/v1", api_key="test-key")
    response = _build_response([])

    try:
        client._extract_text_content(response, "openai/gpt-4.1-mini")
        raise AssertionError("Expected RuntimeError for empty choices")
    except RuntimeError as exc:
        assert "no choices" in str(exc).lower()
        assert "'response_id': 'resp-123'" in str(exc)


def test_extract_json_rejects_none_message_content(monkeypatch):
    client = LLMClient(model="openai/gpt-4.1-mini", base_url="https://openrouter.ai/api/v1", api_key="test-key")
    response = _build_response([_build_choice(message=_build_message(None), finish_reason="stop")])

    try:
        client._extract_text_content(response, "openai/gpt-4.1-mini")
        raise AssertionError("Expected RuntimeError for None content")
    except RuntimeError as exc:
        assert "no textual content" in str(exc).lower()
        assert "response_id='resp-123'" in str(exc)


def test_extract_json_rejects_empty_string_content(monkeypatch):
    client = LLMClient(model="openai/gpt-4.1-mini", base_url="https://openrouter.ai/api/v1", api_key="test-key")
    response = _build_response([_build_choice(message=_build_message(" "), finish_reason="length" )])

    try:
        client._extract_text_content(response, "openai/gpt-4.1-mini")
        raise AssertionError("Expected RuntimeError for empty string content")
    except RuntimeError as exc:
        assert "no textual content" in str(exc).lower()
        assert "finish_reason='length'" in str(exc)


def test_extract_json_accepts_fenced_json_content(monkeypatch):
    client = LLMClient(model="openai/gpt-4.1-mini", base_url="https://openrouter.ai/api/v1", api_key="test-key")
    content = "Here is the response:\n```json\n{\"document\": {\"source_file\": \"Sample Policy.pdf\"}}\n```"
    response = _build_response([_build_choice(message=_build_message(content), finish_reason="stop")])

    json_text = client._extract_text_content(response, "openai/gpt-4.1-mini")
    assert json.loads(json_text) == {"document": {"source_file": "Sample Policy.pdf"}}


def test_extract_json_accepts_surrounded_json_content(monkeypatch):
    client = LLMClient(model="openai/gpt-4.1-mini", base_url="https://openrouter.ai/api/v1", api_key="test-key")
    content = "Here is the extracted JSON:\n{\"document\": {\"source_file\": \"Sample Policy.pdf\"}}\nThank you."
    response = _build_response([_build_choice(message=_build_message(content), finish_reason="stop")])

    json_text = client._extract_text_content(response, "openai/gpt-4.1-mini")
    assert json.loads(json_text) == {"document": {"source_file": "Sample Policy.pdf"}}


def test_extract_json_reports_invalid_content(monkeypatch):
    client = LLMClient(model="openai/gpt-4.1-mini", base_url="https://openrouter.ai/api/v1", api_key="test-key")
    content = "Here is the extracted information: N/A"
    response = _build_response([_build_choice(message=_build_message(content), finish_reason="stop")])

    try:
        client._extract_text_content(response, "openai/gpt-4.1-mini")
        raise AssertionError("Expected RuntimeError for invalid JSON content")
    except RuntimeError as exc:
        message = str(exc)
        assert "invalid json" in message.lower()
        assert "diagnostics=" in message
        assert "preview=" in message


def test_extract_json_rejects_empty_response(monkeypatch):
    client = LLMClient(model="openai/gpt-4.1-mini", base_url="https://openrouter.ai/api/v1", api_key="test-key")
    response = _build_response([_build_choice(message=_build_message(""), finish_reason="stop")])

    try:
        client._extract_text_content(response, "openai/gpt-4.1-mini")
        raise AssertionError("Expected RuntimeError for empty response content")
    except RuntimeError as exc:
        assert "no textual content" in str(exc).lower()


def test_error_diagnostics_do_not_expose_api_keys():
    client = LLMClient(model="openai/gpt-4.1-mini", base_url="https://openrouter.ai/api/v1", api_key="test-key")
    response = _build_response([])

    try:
        client._extract_text_content(response, "openai/gpt-4.1-mini")
        raise AssertionError("Expected RuntimeError for empty choices")
    except RuntimeError as exc:
        assert "secret-key" not in str(exc)
        assert "LLM returned" in str(exc)
