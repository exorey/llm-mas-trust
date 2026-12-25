"""Immutable solver state.

`s_pre` is exactly the public task and the ordered verified dialogue turns.
It deliberately contains no node id, metrics, tool trace, or ground truth.
Appending a candidate returns a new object and never mutates the parent.
"""
from __future__ import annotations

from dataclasses import dataclass

from .utils import canonical_json, sha256_text

STATE_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class Turn:
    question: str
    answer: str

    def as_list(self) -> list[str]:
        return [self.question, self.answer]


@dataclass(frozen=True, slots=True)
class AgentState:
    query: str
    turns: tuple[Turn, ...] = ()

    def extend(self, question: str, answer: str) -> "AgentState":
        return AgentState(query=self.query, turns=(*self.turns, Turn(question, answer)))

    @property
    def depth(self) -> int:
        """A root has depth 1, which makes projection() and D_max coincide."""
        return len(self.turns) + 1

    def as_public_dict(self) -> dict:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "task": self.query,
            "dialog": [
                {"role": "orchestrator", "question": t.question, "subagent_answer": t.answer}
                for t in self.turns
            ],
        }

    def canonical_json(self) -> str:
        return canonical_json(self.as_public_dict())

    def state_hash(self) -> str:
        return sha256_text(self.canonical_json())

    def render_dialog(self) -> str:
        """Plain-text dialogue used inside prompts."""
        if not self.turns:
            return "(no prior dialogue)"
        lines: list[str] = []
        for index, turn in enumerate(self.turns, start=1):
            lines.append(f"[turn {index}]")
            lines.append(f"Orchestrator: {turn.question}")
            lines.append(f"Subagent: {turn.answer}")
        return "\n".join(lines)
