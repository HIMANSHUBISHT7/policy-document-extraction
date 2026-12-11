import os

from src.extraction.llm_client import LLMClient


def test_llm_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4.1-mini")

    client = LLMClient()
    try:
        client._validate_configuration()
        raise AssertionError("Expected configuration validation to fail")
    except RuntimeError as exc:
        assert "LLM_API_KEY" in str(exc)


def test_llm_client_requires_base_url(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4.1-mini")

    client = LLMClient()
    try:
        client._validate_configuration()
        raise AssertionError("Expected configuration validation to fail")
    except RuntimeError as exc:
        assert "LLM_BASE_URL" in str(exc)


def test_llm_client_requires_model(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.delenv("LLM_MODEL", raising=False)

    client = LLMClient()
    try:
        client._validate_configuration()
        raise AssertionError("Expected configuration validation to fail")
    except RuntimeError as exc:
        assert "LLM_MODEL" in str(exc)


def test_llm_client_reads_openrouter_values(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "router-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4.1-mini")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    client = LLMClient()
    api_key, base_url, model = client._validate_configuration()
    assert api_key == "router-key"
    assert base_url == "https://openrouter.ai/api/v1"
    assert model == "openai/gpt-4.1-mini"


def test_llm_client_caps_max_tokens_to_safe_default(monkeypatch):
    monkeypatch.delenv("LLM_MAX_TOKENS", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "router-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4.1-mini")

    client = LLMClient()
    assert client.max_tokens == 7500


def test_main_loads_dotenv_before_llm_validation(monkeypatch):
    import sys

    import main as main_module

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    def fake_load_dotenv():
        monkeypatch.setenv("LLM_API_KEY", "test-key")
        monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
        monkeypatch.setenv("LLM_MODEL", "openai/gpt-4.1-mini")
        return True

    monkeypatch.setattr(main_module, "load_dotenv", fake_load_dotenv)
    monkeypatch.setattr(sys, "argv", ["main.py", "--stage", "extract", "--document", "Sample Policy.pdf"])
    monkeypatch.setattr("src.extraction.pipeline.run_llm_extraction", lambda document_name=None: {})

    main_module.main()
