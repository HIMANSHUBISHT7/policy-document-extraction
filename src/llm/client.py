from __future__ import annotations

import json
import os
from typing import Any


class LLMClient:
    """
    Provider-neutral interface.

    Implement a provider adapter behind this interface. The rest of the
    extraction pipeline only depends on `extract_json`, keeping the project
    adaptable and testable.
    """

    def extract_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        provider = os.getenv("LLM_PROVIDER", "none").lower()
        if provider == "none":
            raise RuntimeError(
                "LLM_PROVIDER is not configured. Set it in .env before running "
                "the LLM extraction stage."
            )

        if provider == "openai":
            return self._openai(system_prompt, user_prompt)

        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

    def _openai(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        from openai import OpenAI

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        model = os.getenv("LLM_MODEL", "gpt-4.1-mini")
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return json.loads(response.choices[0].message.content)
