"""Communication-token counting.

Only the delivered orchestrator question and subagent answer are counted.
Solver samples, tool calls, prompts, role tags and JSON wrappers are excluded.
The tokenizer identity/revision is stored in every pair record.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .config import TokenizerConfig

_SIMPLE_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class TokenCounter(Protocol):
    identity: str

    def count(self, text: str) -> int: ...


@dataclass
class SimpleTokenizer:
    """Deterministic mock tokenizer; never use it for scientific token counts."""

    identity: str = "simple-regex-tokenizer-v1"

    def count(self, text: str) -> int:
        return len(_SIMPLE_TOKEN_RE.findall(text or ""))


class HFTokenizer:
    """HuggingFace tokenizer for the solver model, pinned by id and revision."""

    def __init__(self, model_id: str, revision: str | None = None, local_files_only: bool = False, trust_remote_code: bool = False):
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "transformers is required for tokenizer.kind=hf; install the [gpu] extra "
                "or switch tokenizer.kind=simple for mock-only runs"
            ) from exc
        if not model_id:
            raise ValueError("tokenizer.model_id is required for kind=hf")
        kwargs = {
            "revision": revision,
            "local_files_only": local_files_only,
            "trust_remote_code": trust_remote_code,
        }
        self._tok = AutoTokenizer.from_pretrained(model_id, **kwargs)
        self.identity = f"hf:{model_id}@{revision or 'default'}"

    def count(self, text: str) -> int:
        return len(self._tok.encode(text or "", add_special_tokens=False))


def build_tokenizer(config: TokenizerConfig) -> TokenCounter:
    if config.kind == "simple":
        return SimpleTokenizer()
    return HFTokenizer(
        config.model_id or "",
        revision=config.revision,
        local_files_only=config.local_files_only,
        trust_remote_code=config.trust_remote_code,
    )
