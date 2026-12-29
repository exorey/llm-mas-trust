"""Pure statistical, gate, and adaptive-M functions.

The functions here never perform I/O.  In particular, ground truth never enters
this module: it only sees integer counts of correct solver samples.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Literal, Sequence

GateMode = Literal["strict", "accuracy_first"]


def smoothed_p(n_correct: int, k: int, alpha: float) -> float:
    if k < 1:
        raise ValueError("K must be >= 1")
    if alpha <= 0:
        raise ValueError("alpha must be > 0; smoothing is mandatory")
    if not 0 <= n_correct <= k:
        raise ValueError(f"n_correct={n_correct} is outside [0, {k}]")
    return (n_correct + alpha) / (k + 2.0 * alpha)


def bernoulli_var(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be strictly inside (0, 1), got {p}")
    return p * (1.0 - p)


def information_gain(var_pre: float, var_post: float) -> float:
    """0.5 * log2(Var_pre / Var_post), in bits."""
    if var_pre <= 0.0 or var_post <= 0.0:
        raise ValueError("Variance must be positive; use positive Laplace smoothing")
    return 0.5 * math.log2(var_pre / var_post)


def delta_i_from_probabilities(p_pre: float, p_post: float) -> float:
    """Convenience function used by the confident-error unit test."""
    return information_gain(bernoulli_var(p_pre), bernoulli_var(p_post))


@dataclass(frozen=True, slots=True)
class GateResult:
    accuracy_up: bool
    p_min_ok: bool
    ig_ok: bool
    strict_pass: bool
    passed: bool

    def as_flags(self) -> dict[str, bool]:
        return {
            "accuracy_up": self.accuracy_up,
            "p_min_ok": self.p_min_ok,
            "ig_ok": self.ig_ok,
            "strict_pass": self.strict_pass,
            "passed": self.passed,
        }


def evaluate_gates(
    p_pre: float,
    p_post: float,
    delta_i: float,
    *,
    p_min: float,
    eps_ig: float,
    mode: GateMode = "strict",
) -> GateResult:
    """The accuracy gate is unconditional in every mode."""
    accuracy_up = bool(p_post > p_pre)
    p_min_ok = bool(p_post >= p_min)
    ig_ok = bool(delta_i >= eps_ig)
    strict = accuracy_up and p_min_ok and ig_ok
    if mode == "strict":
        passed = strict
    elif mode == "accuracy_first":
        # Accuracy is still mandatory; only the IG condition is relaxed.
        passed = accuracy_up and p_min_ok
    else:  # pragma: no cover - guarded by config
        raise ValueError(f"unknown gate mode: {mode}")
    return GateResult(
        accuracy_up=accuracy_up,
        p_min_ok=p_min_ok,
        ig_ok=ig_ok,
        strict_pass=strict,
        passed=passed,
    )


def feasible_post_counts(
    n_pre: int,
    *,
    k: int,
    alpha: float,
    p_min: float,
    eps_ig: float,
    mode: GateMode,
) -> list[int]:
    """All n_post values in 0..K that could pass the configured gates.

    An empty list is a mathematical proof that generating N candidates cannot
    produce a selected pair from this baseline, so the node may stop early
    without spending candidate-generation calls.  This is not a heuristic
    pruning rule and never relaxes an accuracy gate.
    """
    p_pre = smoothed_p(n_pre, k, alpha)
    var_pre = bernoulli_var(p_pre)
    feasible: list[int] = []
    for n_post in range(k + 1):
        p_post = smoothed_p(n_post, k, alpha)
        if p_post >= 1.0 or p_post <= 0.0:
            continue
        di = information_gain(var_pre, bernoulli_var(p_post))
        if evaluate_gates(p_pre, p_post, di, p_min=p_min, eps_ig=eps_ig, mode=mode).passed:
            feasible.append(n_post)
    return feasible


@dataclass(frozen=True, slots=True)
class CandidateForSelection:
    candidate_idx: int
    p_post: float
    delta_i: float
    tokens: int


@dataclass(frozen=True, slots=True)
class SelectionResult:
    selected: tuple[int, ...]
    m_cap: int
    tied_with_best: tuple[int, ...] = field(default_factory=tuple)


def rank_key(candidate: CandidateForSelection) -> tuple[float, float, int, int]:
    return (-candidate.p_post, -candidate.delta_i, candidate.tokens, candidate.candidate_idx)


def adaptive_select(
    passed: Sequence[CandidateForSelection],
    *,
    m_cap: int,
    delta_tie: float,
    eps: float = 1e-12,
) -> SelectionResult:
    """Rank, identify the tolerance tie-group, and keep at most m_cap.

    A candidate is tied with the best only when it is within delta_tie on BOTH
    p_post and delta_I.  The best candidate is always retained.  Remaining
    slots are first filled from the tie-group by lower communication cost,
    then by p_post, delta_I, and stable candidate index.  If the tie-group is
    smaller than m_cap, remaining slots are filled with the next-best passing
    candidates in rank_key order.  Every accepted candidate has already passed
    the configured accuracy gate, so this uses free M_cap slots instead of
    dropping eligible pairs on partially passing roots.
    """
    if m_cap < 1:
        return SelectionResult(selected=(), m_cap=0)
    if not passed:
        return SelectionResult(selected=(), m_cap=m_cap)
    ordered = sorted(passed, key=rank_key)
    best = ordered[0]
    tied = [
        c
        for c in ordered
        if (best.p_post - c.p_post) <= delta_tie + eps
        and (best.delta_i - c.delta_i) <= delta_tie + eps
    ]
    tied_tuple = tuple(c.candidate_idx for c in tied)
    chosen = [best.candidate_idx]
    if m_cap > 1:
        rest_tied = [c for c in tied if c.candidate_idx != best.candidate_idx]
        rest_tied.sort(key=lambda c: (c.tokens, -c.p_post, -c.delta_i, c.candidate_idx))
        chosen.extend(c.candidate_idx for c in rest_tied[: max(0, m_cap - 1)])
    if len(chosen) < m_cap:
        tied_ids = {c.candidate_idx for c in tied}
        rest = [c for c in ordered if c.candidate_idx not in tied_ids]
        chosen.extend(c.candidate_idx for c in rest[: m_cap - len(chosen)])
    return SelectionResult(selected=tuple(chosen), m_cap=m_cap, tied_with_best=tied_tuple)


def depth_schedule_cap(
    *,
    depth: int,
    schedule: Sequence[int] | None,
    m_max: int,
) -> int:
    if not schedule:
        return m_max
    # Root depth is 1; schedule[0] applies to depth 1, etc.
    idx = min(max(depth - 1, 0), len(schedule) - 1)
    return max(1, min(m_max, int(schedule[idx])))


def budget_aware_m_cap(
    *,
    depth: int,
    d_max: int,
    remaining_after_round: float,
    k: int,
    n_candidates: int,
    m_max: int,
    m_depth_schedule: Sequence[int] | None = None,
) -> int:
    """Reduce width when the remaining sample budget cannot cover a chain.

    At depth d_max - 1 the selected children are leaves, so no future round is
    required.  Higher up, each child needs at least one full round at every
    expanded depth down to d_max - 1 to guarantee depth.  A future round is
    always at a non-root node, whose s_pre is its parent candidate's s_post:
    the baseline is inherited (no K baseline resampling, no screening), so one
    future round costs only K*N new solver samples.  The cap is a planning
    guardrail; actual traversal is still strictly governed by the node-level
    reservation check.
    """
    cap = depth_schedule_cap(depth=depth, schedule=m_depth_schedule, m_max=m_max)
    unit = k * n_candidates
    future_rounds_per_child = d_max - (depth + 1)
    if future_rounds_per_child <= 0:
        return cap
    affordable = int(remaining_after_round // (unit * future_rounds_per_child))
    return max(1, min(cap, affordable))


def communication_tokens(question: str, answer: str, tokenizer) -> tuple[int, int, int]:
    q_tokens = int(tokenizer.count(question))
    a_tokens = int(tokenizer.count(answer))
    return q_tokens, a_tokens, q_tokens + a_tokens
