"""Local-side client that calls the Qwen Modal app via `.remote()`.

Exposes `generate_text(prompt)` whose return shape matches the
provider-agnostic response dict that `evaluate_record` / `parse_prediction`
in `run_llm.py` consume.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import modal

from cph200c.modal_llm import APP_NAME, Qwen


@dataclass(frozen=True)
class ModalLLMClient:
    app_name: str = APP_NAME
    max_tokens: int = 128
    temperature: float = 0.0

    def __post_init__(self) -> None:
        qwen_cls = modal.Cls.from_name(self.app_name, "Qwen")
        object.__setattr__(self, "_qwen", qwen_cls())

    def generate_text(self, prompt: str) -> dict[str, Any]:
        result = self._qwen.generate.remote(  # type: ignore[attr-defined]
            prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return {
            "response_text": result.get("response_text", ""),
            "response_json": result,
            "model_version": result.get("model_version"),
            "usage_metadata": result.get("usage_metadata", {}),
        }


__all__ = ["ModalLLMClient", "Qwen"]
