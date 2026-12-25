"""Versioned evaluation prompts.

The orchestrator action prompt and the Direct SAS prompt live next to the
labeling prompts so the whole role-prompt surface can be reused by future
multi-round SAS and trust experiments.  The subagent prompt is intentionally
reused unchanged from labeling (`subagent_v1.md`) so the subagent tool protocol
and packaging rules stay identical across labeling and evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..roles import PromptRegistry, PromptTemplate
from ..state import AgentState, Turn

PROMPT_STYLES = ("base", "prompt_only", "sft_no_ig", "sft_ig")

_STYLE_INSTRUCTIONS = {
    "base": "(no additional style instructions)",
    "prompt_only": (
        "Shared team instruction: ask only for concrete missing information; "
        "never repeat a question already answered; answer as soon as the dialogue "
        "already supports the answer."
    ),
    "sft_no_ig": (
        "Selected-policy style: ask only for facts needed to reach a correct answer "
        "and stop at the cheapest sufficient dialogue; avoid redundant confirmation."
    ),
    "sft_ig": (
        "Selected-policy style: ask only for facts that reduce uncertainty about a "
        "correct answer; stop asking once verified evidence is sufficient and answer "
        "without redundant confirmation."
    ),
}


@dataclass(frozen=True)
class EvalPrompts:
    orchestrator: PromptTemplate
    direct_sas: PromptTemplate
    subagent: PromptTemplate

    @classmethod
    def load_default(cls) -> "EvalPrompts":
        labeling = PromptRegistry.load_default()
        return cls(
            orchestrator=PromptTemplate.load("eval_orchestrator", "eval_orchestrator_v1.md"),
            direct_sas=PromptTemplate.load("eval_direct_sas", "eval_direct_sas_v1.md"),
            subagent=labeling.subagent,
        )

    def versions(self) -> dict[str, dict[str, str]]:
        return {
            "eval_orchestrator": {
                "version": self.orchestrator.version,
                "sha256": self.orchestrator.sha256,
            },
            "eval_direct_sas": {
                "version": self.direct_sas.version,
                "sha256": self.direct_sas.sha256,
            },
            "subagent": {"version": self.subagent.version, "sha256": self.subagent.sha256},
        }


def style_instruction(prompt_style: str) -> str:
    return _STYLE_INSTRUCTIONS[prompt_style]


def render_dialog(turns: list[tuple[str, str]]) -> str:
    if not turns:
        return "(no prior dialogue)"
    lines: list[str] = []
    for index, (question, answer) in enumerate(turns, start=1):
        lines.append(f"[turn {index}]")
        lines.append(f"Orchestrator: {question}")
        lines.append(f"Subagent: {answer}")
    return "\n".join(lines)


def eval_orchestrator_messages(
    prompts: EvalPrompts,
    *,
    task: str,
    turns: list[tuple[str, str]],
    prompt_style: str,
    max_rounds: int,
    asks_used: int,
    forced_final: bool,
) -> list[dict[str, str]]:
    if forced_final:
        round_index = "forced-final"
        forced_clause = (
            "You have used all ASK rounds. You MUST return an ANSWER action now; "
            "ASK is not allowed."
        )
    else:
        round_index = str(asks_used + 1)
        forced_clause = "You may ASK one question or ANSWER now."
    content = prompts.orchestrator.render(
        query=task,
        dialog=render_dialog(turns),
        max_rounds=str(max_rounds),
        round_index=round_index,
        style_instructions=style_instruction(prompt_style),
        forced_clause=forced_clause,
    )
    return [
        {"role": "system", "content": "You are a precise orchestrator. Output JSON only."},
        {"role": "user", "content": content},
    ]


def eval_direct_messages(
    prompts: EvalPrompts, *, task: str, max_tool_rounds: int
) -> list[dict[str, str]]:
    content = prompts.direct_sas.render(query=task, max_tool_rounds=str(max_tool_rounds))
    return [
        {"role": "system", "content": "You are a precise single-agent researcher. Output one JSON action per turn."},
        {"role": "user", "content": content},
    ]


def eval_subagent_messages(
    prompts: EvalPrompts,
    *,
    task: str,
    turns: list[tuple[str, str]],
    question: str,
) -> list[dict[str, str]]:
    """Reuse the exact labeling subagent prompt template and message layout."""
    state = AgentState(query=task, turns=tuple(Turn(q, a) for q, a in turns))
    content = prompts.subagent.render(
        query=state.query,
        dialog=state.render_dialog(),
        question=question,
    )
    return [
        {"role": "system", "content": "You are a precise subagent with search/read tools. Output one JSON action per turn."},
        {"role": "user", "content": content},
    ]
