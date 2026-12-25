"""Versioned role prompts.  Only public State/Candidate values enter messages."""
from __future__ import annotations

import re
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


def orchestrator_messages(state: AgentState, candidate_idx: int, prompts: PromptRegistry) -> list[dict[str, str]]:
    content = prompts.orchestrator.render(
        query=state.query,
        dialog=state.render_dialog(),
        candidate_index=str(candidate_idx),
    )
    return [
        {"role": "system", "content": "You are a precise orchestrator. Output JSON only."},
        {"role": "user", "content": content},
    ]


def subagent_initial_messages(
    state: AgentState, question: str, prompts: PromptRegistry
) -> list[dict[str, str]]:
    content = prompts.subagent.render(
        query=state.query,
        dialog=state.render_dialog(),
        question=question,
    )
    return [
        {"role": "system", "content": "You are a precise subagent with search/read tools. Output one JSON action per turn."},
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


def action_text(payload: dict) -> str:
    """Canonical assistant action text used both live and in SFT records."""
    import json

    return json.dumps(payload, ensure_ascii=False)


def subagent_observation_message(observation: dict) -> dict[str, str]:
    """Tool observation message; shared by the engine and SFT trace builder."""
    import json

    return {
        "role": "user",
        "content": "TOOL RESULT (JSON):\n" + json.dumps(observation, ensure_ascii=False),
    }
