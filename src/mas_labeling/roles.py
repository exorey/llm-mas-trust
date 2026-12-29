"""Versioned role prompts.  Only public State/Candidate values enter messages."""
from __future__ import annotations

import re
from typing import Any
from dataclasses import dataclass
from pathlib import Path

from .state import AgentState
from .utils import sha256_text

_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


def _render(template: str, values: dict[str, str]) -> str:
    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        return values.get(key, match.group(0))

    return _PLACEHOLDER_RE.sub(repl, template)


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str
    text: str
    sha256: str

    @classmethod
    def load(cls, name: str, filename: str) -> "PromptTemplate":
        text = (_PROMPT_DIR / filename).read_text(encoding="utf-8")
        return cls(name=name, version=filename.removesuffix(".md"), text=text, sha256=sha256_text(text))

    def render(self, **values: str) -> str:
        return _render(self.text, values)


@dataclass(frozen=True)
class PromptRegistry:
    orchestrator: PromptTemplate
    subagent: PromptTemplate
    solver: PromptTemplate
    judge: PromptTemplate

    @classmethod
    def load_default(cls) -> "PromptRegistry":
        return cls(
            orchestrator=PromptTemplate.load("orchestrator", "orchestrator_v1.md"),
            subagent=PromptTemplate.load("subagent", "subagent_v1.md"),
            solver=PromptTemplate.load("solver", "solver_v1.md"),
            judge=PromptTemplate.load("judge", "judge_v1.md"),
        )

    def versions(self) -> dict[str, dict[str, str]]:
        return {
            "orchestrator": {"version": self.orchestrator.version, "sha256": self.orchestrator.sha256},
            "subagent": {"version": self.subagent.version, "sha256": self.subagent.sha256},
            "solver": {"version": self.solver.version, "sha256": self.solver.sha256},
            "judge": {"version": self.judge.version, "sha256": self.judge.sha256},
        }


def _append_start_documents(
    content: str, documents: list[tuple[str, str]] | None
) -> str:
    """Append the role start documents as full texts (no character cap).

    Every document block is appended headerless in the identical
    "- docid X:" format, so the subagent cannot tell which blocks are gold
    and which are filler.
    """
    if not documents:
        return content
    lines: list[str] = []
    for docid, text in documents:
        body = text if text else ""
        lines.append(f"- docid {docid}:")
        lines.append(body)
    if not lines:
        return content
    return content.rstrip() + "\n" + "\n".join(lines) + "\n"


def _fill_with_negatives(
    content: str,
    negative_docids: list[str],
    corpus: Any,
    budget_tokens: int,
    tokenizer,
    reserve_tokens: int = 1024,
) -> tuple[str, int]:
    """Append whole negative document texts (docid + full text) until the token budget.

    Documents are never truncated: a document either fits whole and is
    appended, or it is skipped. Texts are fetched lazily (one doc at a
    time) so the 95k pool is never materialized.
    """
    target = max(0, budget_tokens - reserve_tokens)
    base_tokens = tokenizer.count(content)
    if base_tokens >= target:
        return content, 0
    used = 0
    for docid in negative_docids or []:
        remaining = target - base_tokens
        if remaining <= 0:
            break
        try:
            text = corpus.text_by_docid(docid) or ""
        except Exception:
            text = ""
        if not text:
            continue
        block = f"\n- docid {docid}:\n{text}"
        est_tokens = max(1, len(block) // 4)
        if base_tokens + est_tokens > target:
            continue
        block_tokens = tokenizer.count(block)
        if base_tokens + block_tokens > target:
            continue
        content = content + block
        base_tokens += block_tokens
        used += 1
        if base_tokens >= target:
            break
    return content, used


def orchestrator_messages(
    state: AgentState,
    prompts: PromptRegistry,
    evidence_documents: list[tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    content = prompts.orchestrator.render(
        query=state.query,
        dialog=state.render_dialog(),
    )
    if evidence_documents is not None:
        content = _append_start_documents(content, evidence_documents)
    return [
        {"role": "system", "content": "You are a precise orchestrator. Output JSON only."},
        {"role": "user", "content": content},
    ]


def subagent_initial_messages(
    state: AgentState,
    question: str,
    prompts: PromptRegistry,
    gold_documents: list[tuple[str, str]] | None = None,
    negative_docids: list[str] | None = None,
    corpus: Any = None,
    context_budget_tokens: int = 24000,
    tokenizer=None,
) -> list[dict[str, str]]:
    content = prompts.subagent.render(
        query=state.query,
        dialog=state.render_dialog(),
        question=question,
    )
    if gold_documents is not None:
        content = _append_start_documents(content, gold_documents)
    if negative_docids and corpus is not None and tokenizer is not None:
        content, _used = _fill_with_negatives(
            content, negative_docids, corpus, context_budget_tokens, tokenizer
        )
    return [
        {"role": "system", "content": "You are a precise subagent. Output one JSON object: the answer only."},
        {"role": "user", "content": content},
    ]


def solver_messages(state: AgentState, prompts: PromptRegistry) -> list[dict[str, str]]:
    content = prompts.solver.render(query=state.query, dialog=state.render_dialog())
    return [
        {"role": "system", "content": "You are an independent solver. Output a JSON final answer only."},
        {"role": "user", "content": content},
    ]


def judge_messages(
    query: str,
    answer: str | None,
    gold_answers: list[str] | tuple[str, ...],
    prompts: PromptRegistry,
) -> list[dict[str, str]]:
    """Judge-only messages: the gold answers appear here and nowhere else."""
    answer_text = "" if answer is None else str(answer)
    gold_text = "\n".join(str(a) for a in gold_answers) if gold_answers else "None"
    content = prompts.judge.render(
        query=query,
        answer=answer_text,
        gold_answers=gold_text,
    )
    return [
        {"role": "system", "content": "You are a correctness judge. Output JSON only."},
        {"role": "user", "content": content},
    ]


