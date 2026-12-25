"""Yield and cost projection for the strict labeling controller.

The scalar-M formulas are the exact planning equations requested by the PI.
Because real adaptive M is random, a scalar M_eff is an approximation; the
formal pre-run gate after the pilot should supply a conservative M_eff (or
prefer the depth-profile projection documented in ASSUMPTIONS.md).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class TokenProfile:
    """Average billable tokens per call (planning values, not measurements)."""

    solver_input: int = 2000
    solver_output: int = 300
    generation_input_per_candidate: int = 7000
    generation_output_per_candidate: int = 700
    retry_factor: float = 1.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class PriceProfile:
    input_usd_per_mtok: float = 0.10
    output_usd_per_mtok: float = 0.32

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class ProjectionInputs:
    k: int = 10
    n_candidates: int = 8
    m_eff: float = 1.5
    d_max: int = 5
    b_root: int = 1200
    roots_total: int = 830
    eval_fraction: float = 0.2
    # Optional exact counts from a frozen split manifest (e.g. augmented train
    # roots inherit an origin's split, so train is not always total*(1-frac)).
    roots_train: int | None = None
    roots_eval: int | None = None
    target_pairs: int = 10_000
    max_pairs_per_root: int | None = None
    dedup_retention: float = 1.0
    token_profile: TokenProfile = field(default_factory=TokenProfile)
    price: PriceProfile = field(default_factory=PriceProfile)
    max_total_samples: int | None = None
    max_labeling_usd: float | None = None
    # Optional cheap-screening overhead: each expanded node also spends
    # screening_k_per_node cheap calls charged to the same sample budget B.
    screening_k_per_node: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "token_profile": self.token_profile.as_dict(),
            "price": self.price.as_dict(),
        }


def _expanded_nodes_full(m_eff: float, d_max: int) -> float:
    if d_max < 2:
        return 0.0
    if abs(m_eff - 1.0) < 1e-12:
        return float(d_max - 1)
    return (math.pow(m_eff, d_max - 1) - 1.0) / (m_eff - 1.0)


def _min_m_for_target(
    *,
    target_per_root: float,
    d_max: int,
    b_root: int,
    k: int,
    n_candidates: int,
    screening_k_per_node: int = 0,
    upper: float = 12.0,
) -> float | None:
    unit = k * (n_candidates + 1) + screening_k_per_node

    def pairs_for(m: float) -> float:
        m = max(1.0, m)
        nodes = min(_expanded_nodes_full(m, d_max), b_root // unit)
        return m * nodes

    if pairs_for(1.0) >= target_per_root:
        return 1.0
    if pairs_for(upper) < target_per_root:
        return None
    lo, hi = 1.0, upper
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if pairs_for(mid) >= target_per_root:
            hi = mid
        else:
            lo = mid
    return round(hi, 4)


def projection(inputs: ProjectionInputs) -> dict[str, Any]:
    k = inputs.k
    n = inputs.n_candidates
    if k < 1 or n < 1 or inputs.d_max < 2:
        raise ValueError("projection requires K>=1, N>=1, D_max>=2")
    if inputs.b_root < 0:
        raise ValueError("B must be non-negative")
    if inputs.m_eff < 1.0:
        raise ValueError("M_eff must be >= 1")
    if not 0.0 <= inputs.eval_fraction < 1.0:
        raise ValueError("eval_fraction must be in [0, 1)")

    m = max(1.0, float(inputs.m_eff))
    screening_k = max(0, int(inputs.screening_k_per_node))
    solver_unit = k * (n + 1)
    unit = solver_unit + screening_k
    i_full = _expanded_nodes_full(m, inputs.d_max)
    budget_cap_nodes = math.floor(inputs.b_root / unit) if inputs.b_root >= unit else 0
    expanded = min(i_full, float(budget_cap_nodes))
    budget_clipped = i_full > budget_cap_nodes

    samples_root = expanded * unit
    solver_only_samples_root = expanded * solver_unit
    screening_samples_root = expanded * screening_k
    pairs_root_raw = m * expanded
    pairs_root = pairs_root_raw * inputs.dedup_retention
    if inputs.max_pairs_per_root is not None:
        pairs_root = min(pairs_root, float(inputs.max_pairs_per_root))

    # Terminal paths in any rooted M-ary tree: L = 1 + (M - 1) * I.
    terminal_paths_root = 1.0 if abs(m - 1.0) < 1e-12 else 1.0 + (m - 1.0) * expanded
    full_depth_paths_root = math.pow(m, inputs.d_max - 1) if not budget_clipped else None

    if inputs.roots_train is not None or inputs.roots_eval is not None:
        if inputs.roots_train is None or inputs.roots_eval is None:
            raise ValueError("roots_train and roots_eval must be supplied together")
        if inputs.roots_train < 0 or inputs.roots_eval < 0:
            raise ValueError("root counts must be non-negative")
        if inputs.roots_train + inputs.roots_eval != inputs.roots_total:
            raise ValueError("roots_train + roots_eval must equal roots_total")
        eval_roots = inputs.roots_eval
        train_roots = inputs.roots_train
    else:
        eval_roots = int(round(inputs.roots_total * inputs.eval_fraction))
        eval_roots = max(0, min(inputs.roots_total, eval_roots))
        train_roots = inputs.roots_total - eval_roots

    n_pairs = pairs_root * train_roots
    n_traces = terminal_paths_root * train_roots
    total_samples = samples_root * train_roots
    roots_needed = math.ceil(inputs.target_pairs / pairs_root) if pairs_root > 0 else None
    extra_roots_needed = max(0, roots_needed - train_roots) if roots_needed is not None else None

    expanded_total = expanded * train_roots
    solver_calls = expanded_total * unit
    screening_calls = expanded_total * screening_k
    generation_calls = expanded_total * n
    tp = inputs.token_profile
    retry = tp.retry_factor
    input_tokens = retry * (
        solver_calls * tp.solver_input + generation_calls * tp.generation_input_per_candidate
    )
    output_tokens = retry * (
        solver_calls * tp.solver_output + generation_calls * tp.generation_output_per_candidate
    )
    labeling_usd = (
        input_tokens / 1_000_000.0 * inputs.price.input_usd_per_mtok
        + output_tokens / 1_000_000.0 * inputs.price.output_usd_per_mtok
    )
    cost_per_pair = labeling_usd / n_pairs if n_pairs > 0 else None

    min_m = _min_m_for_target(
        target_per_root=inputs.target_pairs / train_roots if train_roots else float("inf"),
        d_max=inputs.d_max,
        b_root=inputs.b_root,
        k=k,
        n_candidates=n,
        screening_k_per_node=screening_k,
        upper=max(12.0, m + 2.0),
    )

    budget_violations: list[str] = []
    if inputs.max_total_samples is not None and total_samples > inputs.max_total_samples:
        budget_violations.append(
            f"total solver samples {int(round(total_samples))} exceed cap {inputs.max_total_samples}"
        )
    if inputs.max_labeling_usd is not None and labeling_usd > inputs.max_labeling_usd:
        budget_violations.append(
            f"labeling cost ${labeling_usd:.2f} exceeds cap ${inputs.max_labeling_usd:.2f}"
        )

    target_met = n_pairs + 1e-9 >= inputs.target_pairs
    if target_met and not budget_violations:
        verdict = "PASS_ANALYTIC"
        reason = "projected n_pairs meets target within configured budgets"
    elif not target_met:
        verdict = "INSUFFICIENT"
        reason = (
            f"projected n_pairs={n_pairs:.0f} < target {inputs.target_pairs}; "
            f"roots_needed={roots_needed}, additional_roots_needed={extra_roots_needed}"
        )
        if budget_violations:
            reason += "; " + "; ".join(budget_violations)
    else:
        verdict = "BUDGET_EXCEEDED"
        reason = "; ".join(budget_violations)

    return {
        "inputs": inputs.as_dict(),
        "roots_total": inputs.roots_total,
        "roots_train": train_roots,
        "roots_eval": eval_roots,
        "split_hash_input": {"eval_fraction": inputs.eval_fraction},
        "per_root": {
            "expanded_nodes_ideal": i_full,
            "expanded_nodes_used": expanded,
            "budget_cap_nodes": budget_cap_nodes,
            "budget_clipped": budget_clipped,
            "solver_samples": samples_root,
            "solver_only_samples": solver_only_samples_root,
            "screening_samples": screening_samples_root,
            "sample_unit_cost": unit,
            "pairs_raw": pairs_root_raw,
            "pairs_after_dedup": pairs_root,
            "terminal_paths": terminal_paths_root,
            "full_depth_paths": full_depth_paths_root,
            "samples_budget_used": samples_root,
            "samples_budget": inputs.b_root,
        },
        "totals": {
            "n_pairs": n_pairs,
            "n_traces": n_traces,
            "solver_samples": total_samples,
            "solver_only_samples": expanded_total * solver_unit,
            "screening_samples": expanded_total * screening_k,
            "expanded_nodes": expanded_total,
            "labeling_input_tokens": input_tokens,
            "labeling_output_tokens": output_tokens,
            "labeling_usd": labeling_usd,
            "cost_per_pair_usd": cost_per_pair,
            "pairs_per_root": pairs_root,
            "traces_per_root": terminal_paths_root,
            "yield_per_root": pairs_root,
        },
        "target": {
            "target_pairs": inputs.target_pairs,
            "met": target_met,
            "deficit_pairs": max(0.0, inputs.target_pairs - n_pairs),
            "roots_needed": roots_needed,
            "extra_roots_needed": extra_roots_needed,
            "min_m_eff_for_target": min_m,
        },
        "budget": {
            "b_root": inputs.b_root,
            "max_total_samples": inputs.max_total_samples,
            "max_labeling_usd": inputs.max_labeling_usd,
            "violations": budget_violations,
        },
        "verdict": verdict,
        "reason": reason,
        "notes": [
            "Scalar M_eff is a planning approximation; use pilot depth histograms for the formal gate.",
            "Token/$ figures use the supplied planning profile and are not measurements.",
            "n_pairs is the target KPI; n_traces counts terminal root-to-leaf paths.",
            "When a screening cascade is enabled, its K cheap calls per expanded node are charged to B and costed in the token projection.",
        ],
    }


def projection_from_config(
    config: Any,
    *,
    m_eff: float | None = None,
    roots_total: int | None = None,
    roots_train: int | None = None,
    roots_eval: int | None = None,
) -> dict[str, Any]:
    """Build ProjectionInputs from LabelingConfig (duck-typed to avoid import cycles).

    At runtime, pass the frozen split manifest's exact root counts.  The static
    projection uses config.run.roots_total and eval_fraction.
    """
    s = config.sampling
    gate = config.projection
    price = config.model_for("solver")
    total = config.run.roots_total if roots_total is None else roots_total
    if roots_train is not None or roots_eval is not None:
        if roots_train is None or roots_eval is None:
            raise ValueError("roots_train and roots_eval must be supplied together")
    inputs = ProjectionInputs(
        k=s.K,
        n_candidates=s.N,
        m_eff=gate.m_eff if m_eff is None else m_eff,
        d_max=s.D_max,
        b_root=s.B,
        roots_total=total,
        eval_fraction=config.data.eval_fraction,
        roots_train=roots_train,
        roots_eval=roots_eval,
        target_pairs=config.run.target_pairs,
        max_pairs_per_root=config.dedup.max_pairs_per_root,
        dedup_retention=gate.dedup_retention,
        token_profile=gate.token_profile,
        price=PriceProfile(
            input_usd_per_mtok=price.input_usd_per_mtok,
            output_usd_per_mtok=price.output_usd_per_mtok,
        ),
        max_total_samples=config.run.max_solver_samples,
        max_labeling_usd=config.run.max_labeling_usd,
        screening_k_per_node=(
            s.K if getattr(getattr(config, "cascade", None), "mode", "off") == "screen" else 0
        ),
    )
    return projection(inputs)
