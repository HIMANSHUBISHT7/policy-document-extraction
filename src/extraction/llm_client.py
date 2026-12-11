from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any


class LLMClient:
    def __init__(
        self,
        model: str | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        intermediate_dir: Path | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.model = model or os.getenv("LLM_MODEL")
        self.base_url = base_url or os.getenv("LLM_BASE_URL")
        self.api_key = (
            api_key
            or os.getenv("LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )
        self.provider_preference = (os.getenv("LLM_PROVIDER_PREFERENCE") or "").strip() or None
        self.max_tokens = self._resolve_max_tokens(max_tokens)
        self.intermediate_dir = intermediate_dir or Path(__file__).resolve().parents[2] / "data" / "intermediate"

    def _resolve_max_tokens(self, explicit_max_tokens: int | None = None) -> int:
        raw_value = os.getenv("LLM_MAX_TOKENS")
        safe_cap = 7500
        candidate = explicit_max_tokens
        if candidate is None:
            if raw_value is None or not raw_value.strip():
                candidate = safe_cap
            else:
                try:
                    candidate = int(raw_value)
                except ValueError:
                    candidate = safe_cap
        if candidate is None or candidate <= 0:
            return safe_cap
        return min(int(candidate), safe_cap)

    def _validate_configuration(self) -> tuple[str, str, str]:
        if not self.api_key:
            raise RuntimeError(
                "LLM configuration error: LLM_API_KEY is required. Set LLM_API_KEY or OPENAI_API_KEY before running the extraction stage."
            )
        # If using Gemini models, a base_url is not required (Gemini uses the
        # Google GenAI SDK with an API key). For other providers (OpenRouter/OpenAI)
        # a base_url is expected.
        model = self.model or ""
        model_l = model.lower()
        if not model_l.startswith("gemini") and not self.base_url:
            raise RuntimeError(
                "LLM configuration error: LLM_BASE_URL is required. Set LLM_BASE_URL to your OpenAI-compatible endpoint (for example, OpenRouter)."
            )
        if not self.model:
            raise RuntimeError(
                "LLM configuration error: LLM_MODEL is required. Set LLM_MODEL before running the extraction stage."
            )
        return self.api_key, self.base_url, self.model

    def _resolve_field(self, source: Any, field: str) -> Any:
        if source is None:
            return None
        if isinstance(source, dict):
            return source.get(field)
        return getattr(source, field, None)

    def _get_safe_error_info(self, error: Any) -> dict[str, Any]:
        if error is None:
            return {}
        return {
            "code": self._resolve_field(error, "code"),
            "type": self._resolve_field(error, "type"),
            "message": self._resolve_field(error, "message"),
        }

    def _get_safe_usage_info(self, usage: Any) -> dict[str, Any]:
        if usage is None:
            return {}
        return {
            "prompt_tokens": self._resolve_field(usage, "prompt_tokens"),
            "completion_tokens": self._resolve_field(usage, "completion_tokens"),
            "total_tokens": self._resolve_field(usage, "total_tokens"),
        }

    def _get_safe_response_diagnostics(self, response: Any, model: str) -> dict[str, Any]:
        if response is None:
            return {
                "model": model,
                "response_id": None,
                "object": None,
                "created": None,
                "choices_length": 0,
                "usage": {},
                "provider": None,
                "error": {},
            }

        choices = self._resolve_field(response, "choices")
        return {
            "model": self._resolve_field(response, "model") or model,
            "response_id": self._resolve_field(response, "id"),
            "object": self._resolve_field(response, "object"),
            "created": self._resolve_field(response, "created"),
            "choices_length": len(choices) if isinstance(choices, (list, tuple)) else None,
            "usage": self._get_safe_usage_info(self._resolve_field(response, "usage")),
            "provider": self._resolve_field(response, "provider"),
            "error": self._get_safe_error_info(self._resolve_field(response, "error")),
        }

    def _serialize_response(self, response: Any) -> Any:
        if response is None or isinstance(response, (str, bool, int, float)):
            return response

        if isinstance(response, dict):
            return {str(key): self._serialize_response(value) for key, value in response.items()}

        if isinstance(response, (list, tuple)):
            return [self._serialize_response(value) for value in response]

        if hasattr(response, "to_dict_recursive"):
            try:
                return self._serialize_response(response.to_dict_recursive())
            except Exception:
                pass

        if hasattr(response, "to_dict"):
            try:
                return self._serialize_response(response.to_dict())
            except Exception:
                pass

        if hasattr(response, "__dict__"):
            return self._serialize_response(vars(response))

        return str(response)

    def _build_raw_response_record(
        self,
        response: Any,
        model: str,
        document_name: str | None,
        user_prompt: str,
    ) -> dict[str, Any]:
        prompt_preview = user_prompt.strip()
        if len(prompt_preview) > 500:
            prompt_preview = prompt_preview[:500] + "..."

        return {
            "document_name": document_name,
            "model": model,
            "prompt_preview": prompt_preview,
            "response_diagnostics": self._get_safe_response_diagnostics(response, model),
            "raw_response": self._serialize_response(response),
        }

    def _persist_raw_response(self, record: dict[str, Any]) -> None:
        try:
            self.intermediate_dir.mkdir(parents=True, exist_ok=True)
            output_path = self.intermediate_dir / "raw_llm_responses.json"
            existing: list[dict[str, Any]] = []
            if output_path.exists():
                text = output_path.read_text(encoding="utf-8").strip()
                if text:
                    loaded = json.loads(text)
                    if isinstance(loaded, list):
                        existing = loaded
                    else:
                        existing = [loaded]
            existing.append(record)
            output_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            return

    def _extract_json_from_text(self, content: str) -> str:
        json_block = self._find_json_block(content)
        if json_block is None:
            raise ValueError("No valid JSON block found in model content.")
        return json_block

    def _find_json_block(self, text: str) -> str | None:
        if not isinstance(text, str):
            return None

        text = text.strip()
        if not text:
            return None

        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            pass

        fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
        if fenced_match:
            candidate = fenced_match.group(1).strip()
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass

        candidate = self._extract_json_by_brace_scan(text)
        if candidate is not None:
            return candidate

        return None

    def _extract_json_by_brace_scan(self, text: str) -> str | None:
        start = text.find("{")
        while start != -1:
            depth = 0
            for index in range(start, len(text)):
                char = text[index]
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start : index + 1].strip()
                        try:
                            json.loads(candidate)
                            return candidate
                        except json.JSONDecodeError:
                            break
            start = text.find("{", start + 1)
        return None

    def _extract_text_content(self, response: Any, model: str) -> str:
        diagnostics = self._get_safe_response_diagnostics(response, model)
        if response is None:
            raise RuntimeError(
                "LLM returned no response for the extraction prompt. "
                f"diagnostics={diagnostics}"
            )

        response_id = self._resolve_field(response, "id")
        choices = self._resolve_field(response, "choices")
        if not isinstance(choices, (list, tuple)) or len(choices) == 0:
            raise RuntimeError(
                "LLM returned no choices for the extraction prompt. "
                f"diagnostics={diagnostics}"
            )

        first_choice = choices[0]
        message = self._resolve_field(first_choice, "message")
        if message is None:
            finish_reason = self._resolve_field(first_choice, "finish_reason")
            raise RuntimeError(
                "LLM returned a choice without a message. "
                f"model={model} response_id={response_id!r} finish_reason={finish_reason!r} diagnostics={diagnostics}"
            )

        content = self._resolve_field(message, "content")
        finish_reason = self._resolve_field(first_choice, "finish_reason")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(
                "LLM returned no textual content for the extraction prompt. "
                f"model={model} response_id={response_id!r} finish_reason={finish_reason!r} diagnostics={diagnostics}"
            )

        try:
            return self._extract_json_from_text(content)
        except ValueError as exc:
            preview = content.strip()
            if len(preview) > 200:
                preview = preview[:200] + "..."
            raise RuntimeError(
                "LLM returned invalid JSON content for the extraction prompt. "
                f"model={model} response_id={response_id!r} finish_reason={finish_reason!r} diagnostics={diagnostics} preview={preview!r}"
            ) from exc

    def extract_json(self, system_prompt: str, user_prompt: str, document_name: str | None = None) -> dict[str, Any]:
        api_key, base_url, model = self._validate_configuration()
        model_l = (model or "").lower()

        # Gemini provider path (Google GenAI SDK)
        if model_l.startswith("gemini"):
            try:
                from google import genai
            except Exception as exc:  # pragma: no cover
                raise RuntimeError("Google GenAI SDK is not installed.") from exc

            client = genai.Client(api_key=api_key)

            # Compose input preserving system/user semantics
            input_steps = [
                {"type": "system_instruction", "text": system_prompt},
                {"type": "user_input", "content": [{"type": "text", "text": user_prompt}]},
            ]

            # Use the models.generate_content interface with GenerateContentConfig
            cfg = genai.types.GenerateContentConfig(response_mime_type="application/json")
            # call generate_content on models
            raw_gemini_resp = client.models.generate_content(
                model=model,
                contents=system_prompt + "\n\n" + user_prompt,
                config=cfg,
            )

            # extract text per requirement
            content_text = getattr(raw_gemini_resp, "text", None)
            if content_text is None:
                content_text = str(raw_gemini_resp)

            # keep raw SDK response for persistence, but normalise for downstream
            response = {
                "id": getattr(raw_gemini_resp, "id", None),
                "model": model,
                "choices": [{"message": {"content": content_text}, "finish_reason": None}],
            }
            raw_response_for_persist = raw_gemini_resp
        else:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("OpenAI SDK is not installed.") from exc

            client = OpenAI(api_key=api_key, base_url=base_url)
            completion_kwargs = {
                "model": model,
                "temperature": 0,
                "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }

            if self.provider_preference is not None:
                completion_kwargs["extra_body"] = {
                    "provider": {
                        "order": [self.provider_preference],
                        "allow_fallbacks": False,
                    }
                }

            response = client.chat.completions.create(**completion_kwargs)
            raw_response_for_persist = response

        # persist the original/raw SDK response (Gemini raw or OpenAI raw)
        self._persist_raw_response(
            self._build_raw_response_record(raw_response_for_persist, model, document_name, user_prompt)
        )

        content = self._extract_text_content(response, model)
        return json.loads(content)


__all__ = ["LLMClient"]
