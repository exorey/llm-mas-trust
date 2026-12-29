"""Statistical metrics, hard gates and adaptive selection (pure functions)."""
from __future__ import annotations

import math

import pytest

from mas_labeling.metrics import (
    CandidateForSelection,
    adaptive_select,
    bernoulli_var,
    budget_aware_m_cap,
    communication_tokens,
    delta_i_from_probabilities,
    depth_schedule_cap,
    evaluate_gates,
    feasible_post_counts,
    information_gain,
    rank_key,
    smoothed_p,
)
from mas_labeling.tokenizer import SimpleTokenizer


# ---------------------------------------------------------------- smoothing
def test_smoothing_is_mandatory_and_strictly_inside_unit_interval():
    # Raw p=0 and p=1 must never occur: Laplace smoothing keeps variance > 0.
    p0 = smoothed_p(0, 10, 0.5)
    p1 = smoothed_p(10, 10, 0.5)
    assert p0 == pytest.approx(0.5 / 11.0)
    assert p1 == pytest.approx(10.5 / 11.0)
    assert 0.0 < p0 < p1 < 1.0
    assert bernoulli_var(p0) > 0.0
    assert bernoulli_var(p1) > 0.0
    assert math.isfinite(information_gain(bernoulli_var(p0), bernoulli_var(p1)))
    assert smoothed_p(0, 1, 0.5) == pytest.approx(0.25)
    assert smoothed_p(1, 1, 0.5) == pytest.approx(0.75)


def test_smoothing_rejects_bad_inputs():
    with pytest.raises(ValueError):
        smoothed_p(0, 10, 0.0)
    with pytest.raises(ValueError):
        smoothed_p(0, 10, -0.1)
    with pytest.raises(ValueError):
        smoothed_p(11, 10, 0.5)
    with pytest.raises(ValueError):
        smoothed_p(-1, 10, 0.5)
    with pytest.raises(ValueError):
        smoothed_p(0, 0, 0.5)
    with pytest.raises(ValueError):
        bernoulli_var(0.0)
    with pytest.raises(ValueError):
        bernoulli_var(1.0)
    with pytest.raises(ValueError):
        information_gain(0.0, 0.2)


def test_information_gain_formula_symmetric_and_zero_at_same_variance():
    p_a = smoothed_p(5, 10, 0.5)
    p_b = smoothed_p(7, 10, 0.5)
    expected = 0.5 * math.log2((p_a * (1 - p_a)) / (p_b * (1 - p_b)))
    assert information_gain(bernoulli_var(p_a), bernoulli_var(p_b)) == pytest.approx(expected)
    assert delta_i_from_probabilities(p_a, p_b) == pytest.approx(expected)
    # p=0.5 and p=0.5 have the same variance -> zero bits even if p changed.
    assert delta_i_from_probabilities(0.5, 0.5) == pytest.approx(0.0)
    # Symmetric Bernoulli variances: p=0.1 -> p=0.9 gives exactly zero bits.
    assert delta_i_from_probabilities(0.1, 0.9) == pytest.approx(0.0, abs=1e-12)


# -------------------------------------------------------------------- gates
def test_confident_error_jump_is_rejected():
    """p=0.5 -> p=0.05 is a large IG change but must never pass (accuracy gets worse)."""
    delta_i = delta_i_from_probabilities(0.5, 0.05)
    assert delta_i >= 0.05  # information gain alone is large
    strict = evaluate_gates(0.5, 0.05, delta_i, p_min=0.6, eps_ig=0.05, mode="strict")
    assert strict.accuracy_up is False
    assert strict.p_min_ok is False
    assert strict.strict_pass is False
    assert strict.passed is False
    loose = evaluate_gates(0.5, 0.05, delta_i, p_min=0.6, eps_ig=0.05, mode="accuracy_first")
    assert loose.passed is False  # accuracy gate is never disabled
    # A high IG cannot rescue a decrease even from an already-high baseline.
    high_down = evaluate_gates(0.9, 0.7, 0.2, p_min=0.6, eps_ig=0.05, mode="accuracy_first")
    assert high_down.ig_ok and high_down.p_min_ok and not high_down.accuracy_up
    assert high_down.passed is False


def test_strict_gate_requires_all_three_conditions():
    # accuracy up + p_min ok + IG ok
    ok = evaluate_gates(0.5, 0.7, 0.12, p_min=0.6, eps_ig=0.05, mode="strict")
    assert (ok.accuracy_up, ok.p_min_ok, ok.ig_ok, ok.strict_pass, ok.passed) == (
        True,
        True,
        True,
        True,
        True,
    )
    # accuracy up + p_min ok, but IG too small -> strict rejects
    low_ig = evaluate_gates(0.60, 0.62, 0.01, p_min=0.6, eps_ig=0.05, mode="strict")
    assert low_ig.accuracy_up and low_ig.p_min_ok and not low_ig.ig_ok
    assert low_ig.strict_pass is False and low_ig.passed is False
    # accuracy up + IG ok, but below p_min -> reject
    low_p = evaluate_gates(0.20, 0.55, 0.5, p_min=0.6, eps_ig=0.05, mode="strict")
    assert low_p.accuracy_up and low_p.ig_ok and not low_p.p_min_ok
    assert low_p.passed is False
    # Boundary: p_post == p_min passes p_min, but p_post == p_pre is not "up".
    at_min = evaluate_gates(0.55, 0.60, 0.2, p_min=0.6, eps_ig=0.05, mode="strict")
    assert at_min.p_min_ok and at_min.strict_pass and at_min.passed
    equal = evaluate_gates(0.6, 0.6, 0.0, p_min=0.6, eps_ig=0.0, mode="accuracy_first")
    assert not equal.accuracy_up and not equal.passed
    # eps boundary is inclusive (>=)
    edge = evaluate_gates(0.5, 0.7, 0.05, p_min=0.6, eps_ig=0.05, mode="strict")
    assert edge.ig_ok and edge.passed
    flags = ok.as_flags()
    assert flags == {
        "accuracy_up": True,
        "p_min_ok": True,
        "ig_ok": True,
        "strict_pass": True,
        "passed": True,
    }
    with pytest.raises(ValueError):
        evaluate_gates(0.5, 0.7, 0.2, p_min=0.6, eps_ig=0.05, mode="bogus")  # type: ignore[arg-type]


def test_accuracy_first_relaxes_only_information_gain():
    # accuracy up + p_min ok + IG too small: strict rejects, accuracy_first accepts.
    strict = evaluate_gates(0.5909, 0.6818, 0.01, p_min=0.6, eps_ig=0.05, mode="strict")
    loose = evaluate_gates(0.5909, 0.6818, 0.01, p_min=0.6, eps_ig=0.05, mode="accuracy_first")
    assert strict.strict_pass is False and strict.passed is False
    assert loose.strict_pass is False and loose.passed is True
    assert loose.accuracy_up and loose.p_min_ok and not loose.ig_ok
    # accuracy_first still rejects wrong direction or p_min failure.
    assert not evaluate_gates(0.7, 0.65, 0.2, p_min=0.6, eps_ig=0.05, mode="accuracy_first").passed
    assert not evaluate_gates(0.3, 0.5, 0.2, p_min=0.6, eps_ig=0.05, mode="accuracy_first").passed


# --------------------------------------------------- exact early-stop proof
def test_feasible_post_counts_matches_gate_enumeration():
    kwargs = dict(k=10, alpha=0.5, p_min=0.6, eps_ig=0.05)
    # Baseline n_pre=5 (p=0.5): n_post=6 is below p_min; 7..10 pass strict.
    assert feasible_post_counts(5, mode="strict", **kwargs) == [7, 8, 9, 10]
    # Baseline n_pre=0: p=0.5/11; n_post=10 has the SAME Bernoulli variance
    # (symmetry around 0.5), so Delta-I = 0 and no post count can pass.
    assert smoothed_p(0, 10, 0.5) + smoothed_p(10, 10, 0.5) == pytest.approx(1.0)
    assert feasible_post_counts(0, mode="strict", **kwargs) == []
    # ...but accuracy_first ignores IG, so any n_post with p_post > p_pre and
    # p_post >= p_min passes: (n+0.5)/11 >= 0.6 -> n >= 7.
    assert feasible_post_counts(0, mode="accuracy_first", **kwargs) == [7, 8, 9, 10]
    # Baseline n_pre=10: nothing can strictly improve on p=10.5/11.
    assert feasible_post_counts(10, mode="strict", **kwargs) == []
    assert feasible_post_counts(10, mode="accuracy_first", **kwargs) == []
    # Baseline n_pre=9: only n_post=10 passes.
    assert feasible_post_counts(9, mode="strict", **kwargs) == [10]
    # Every returned n_post must satisfy the gate, every omitted one must fail.
    for n_pre in range(11):
        p_pre = smoothed_p(n_pre, 10, 0.5)
        var_pre = bernoulli_var(p_pre)
        feasible = feasible_post_counts(n_pre, mode="strict", **kwargs)
        for n_post in range(11):
            p_post = smoothed_p(n_post, 10, 0.5)
            var_post = bernoulli_var(p_post)
            di = information_gain(var_pre, var_post)
            gate = evaluate_gates(p_pre, p_post, di, p_min=0.6, eps_ig=0.05, mode="strict")
            assert (n_post in feasible) == gate.passed, (n_pre, n_post)


def test_feasible_post_counts_large_eps_is_empty_for_low_baseline_only():
    # eps_ig huge -> even n_pre=9 (0.72 bits to n_post=10) has no feasible pass.
    assert feasible_post_counts(9, k=10, alpha=0.5, p_min=0.6, eps_ig=2.0, mode="strict") == []
    assert feasible_post_counts(5, k=10, alpha=0.5, p_min=0.6, eps_ig=2.0, mode="strict") == []
    # With accuracy_first, IG is irrelevant -> n_pre=5 can still reach p_min.
    assert feasible_post_counts(5, k=10, alpha=0.5, p_min=0.6, eps_ig=2.0, mode="accuracy_first") == [7, 8, 9, 10]


# ---------------------------------------------------------- adaptive select
def _c(idx: int, p: float, di: float, tokens: int) -> CandidateForSelection:
    return CandidateForSelection(candidate_idx=idx, p_post=p, delta_i=di, tokens=tokens)


def test_rank_key_orders_by_p_desc_delta_desc_tokens_asc_then_index():
    candidates = [
        _c(3, 0.7, 0.20, 10),
        _c(1, 0.9, 0.10, 30),
        _c(2, 0.9, 0.10, 20),
        _c(0, 0.9, 0.30, 50),
    ]
    ordered = sorted(candidates, key=rank_key)
    assert [c.candidate_idx for c in ordered] == [0, 2, 1, 3]


def test_separated_best_fills_remaining_slots_with_next_passing():
    # Best is clearly ahead on p_post (0.90 vs 0.80 > delta_tie 0.05), but all
    # candidates already passed the accuracy gate, so free M_cap slots are
    # filled in rank order after the tie-group.
    passed = [_c(0, 0.90, 0.40, 100), _c(1, 0.80, 0.40, 10), _c(2, 0.79, 0.39, 11)]
    result = adaptive_select(passed, m_cap=3, delta_tie=0.05)
    assert result.selected == (0, 1, 2)
    assert result.tied_with_best == (0,)
    assert adaptive_select(passed, m_cap=2, delta_tie=0.05).selected == (0, 1)
    assert adaptive_select(passed, m_cap=1, delta_tie=0.05).selected == (0,)


def test_single_passing_candidate_yields_m1():
    result = adaptive_select([_c(4, 0.8, 0.2, 10)], m_cap=3, delta_tie=0.05)
    assert result.selected == (4,)
    assert result.tied_with_best == (4,)


def test_tie_group_requires_both_metrics_within_delta_tie():
    # Candidate 1 is within 0.05 on p_post but 0.10 behind on delta_I -> not tied.
    passed = [
        _c(0, 0.80, 0.20, 50),
        _c(1, 0.78, 0.10, 5),   # cheap, close on p, far on delta_I
        _c(2, 0.79, 0.19, 60),  # tied on both (within 0.01/0.01)
    ]
    result = adaptive_select(passed, m_cap=2, delta_tie=0.05)
    assert result.selected[0] == 0
    assert 1 not in result.selected
    assert set(result.selected) == {0, 2}
    assert set(result.tied_with_best) == {0, 2}


def test_tied_candidates_prefer_lower_communication_tokens():
    # All tied on p_post and delta_I; candidate 2 is cheapest, candidate 1 is
    # the most expensive, and the best (idx 0) is kept regardless of cost.
    passed = [
        _c(0, 0.80, 0.20, 50),
        _c(1, 0.795, 0.195, 200),
        _c(2, 0.79, 0.19, 10),
        _c(3, 0.792, 0.192, 30),
    ]
    result = adaptive_select(passed, m_cap=3, delta_tie=0.05)
    assert result.selected == (0, 2, 3)
    assert 1 not in result.selected
    assert set(result.tied_with_best) == {0, 1, 2, 3}


def test_adaptive_selection_respects_m_cap_and_empty_cases():
    passed = [
        _c(0, 0.80, 0.20, 50),
        _c(1, 0.79, 0.19, 20),
        _c(2, 0.78, 0.18, 10),
        _c(3, 0.77, 0.17, 5),
    ]
    # Best (idx 0) is always kept; all four are tied within delta_tie, so the
    # remaining slot goes to the cheapest tied candidate (idx 3 costs 5).
    assert adaptive_select(passed, m_cap=2, delta_tie=0.05).selected == (0, 3)
    assert adaptive_select(passed, m_cap=1, delta_tie=0.05).selected == (0,)
    assert adaptive_select(passed, m_cap=0, delta_tie=0.05).selected == ()
    assert adaptive_select([], m_cap=3, delta_tie=0.05).selected == ()
    # Exact tie on p/delta and tokens falls back to lower candidate index.
    same = [_c(5, 0.8, 0.2, 10), _c(2, 0.8, 0.2, 10)]
    assert adaptive_select(same, m_cap=2, delta_tie=0.05).selected == (2, 5)
    # Candidate just outside the 0.05 tolerance is not tied (inclusive boundary test).
    edge = [_c(0, 0.80, 0.20, 50), _c(1, 0.75, 0.15, 10)]
    assert adaptive_select(edge, m_cap=3, delta_tie=0.05).selected == (0, 1)
    outside = [_c(0, 0.80, 0.20, 50), _c(1, 0.749, 0.15, 10)]
    assert adaptive_select(outside, m_cap=3, delta_tie=0.05).selected == (0, 1)
    assert adaptive_select(outside, m_cap=1, delta_tie=0.05).selected == (0,)


def test_adaptive_selection_fills_free_slots_with_partial_passing_candidates():
    # Mirrors a partially passing root: one 8/8 candidate and two 6/8 passing
    # candidates.  The best has no statistical tie, but M_cap=2/3 must not
    # waste passing pairs.
    passed = [_c(3, 0.944, 0.40, 20), _c(0, 0.722, 0.30, 10), _c(5, 0.722, 0.30, 30)]
    result = adaptive_select(passed, m_cap=2, delta_tie=0.05)
    assert result.selected == (3, 0)
    assert result.tied_with_best == (3,)
    result3 = adaptive_select(passed, m_cap=3, delta_tie=0.05)
    assert result3.selected == (3, 0, 5)


# ----------------------------------------------------- depth & budget caps
def test_depth_schedule_cap_indexes_from_root_depth_one():
    schedule = [3, 2, 1]
    assert depth_schedule_cap(depth=1, schedule=schedule, m_max=3) == 3
    assert depth_schedule_cap(depth=2, schedule=schedule, m_max=3) == 2
    assert depth_schedule_cap(depth=3, schedule=schedule, m_max=3) == 1
    assert depth_schedule_cap(depth=4, schedule=schedule, m_max=3) == 1  # clamps to last
    assert depth_schedule_cap(depth=2, schedule=None, m_max=3) == 3
    assert depth_schedule_cap(depth=2, schedule=[5], m_max=3) == 3


def test_budget_aware_m_cap_accounts_for_future_inherited_rounds():
    # depth 2 of D=3: selected children are leaves -> no future round needed.
    assert (
        budget_aware_m_cap(
            depth=2, d_max=3, remaining_after_round=0, k=10, n_candidates=8, m_max=3
        )
        == 3
    )
    # depth 1 of D=3: each child needs one future round; the child inherits its
    # baseline from the parent candidate's n_post, so the unit is K*N = 80.
    assert (
        budget_aware_m_cap(
            depth=1, d_max=3, remaining_after_round=270, k=10, n_candidates=8, m_max=3
        )
        == 3
    )
    assert (
        budget_aware_m_cap(
            depth=1, d_max=3, remaining_after_round=180, k=10, n_candidates=8, m_max=3
        )
        == 2
    )
    assert (
        budget_aware_m_cap(
            depth=1, d_max=3, remaining_after_round=10, k=10, n_candidates=8, m_max=3
        )
        == 1  # never less than 1; exact node reservation still prevents overspend
    )
    # depth 1 of D=4: each child needs two future rounds (2 * 80 = 160).
    assert (
        budget_aware_m_cap(
            depth=1, d_max=4, remaining_after_round=360, k=10, n_candidates=8, m_max=3
        )
        == 2
    )
    # In particular future rounds cost K*N, not K*(N+1): 160 covers 2 children.
    assert (
        budget_aware_m_cap(
            depth=1,
            d_max=3,
            remaining_after_round=160,
            k=10,
            n_candidates=8,
            m_max=3,
        )
        == 2
    )
    # Depth schedule caps width regardless of budget.
    assert (
        budget_aware_m_cap(
            depth=1,
            d_max=3,
            remaining_after_round=10_000,
            k=10,
            n_candidates=8,
            m_max=3,
            m_depth_schedule=[1, 3],
        )
        == 1
    )


def test_communication_tokens_count_only_question_and_answer():
    tokenizer = SimpleTokenizer()
    q = "Which river flows through Paris?"
    a = "The Seine."
    q_tokens, a_tokens, total = communication_tokens(q, a, tokenizer)
    assert q_tokens == tokenizer.count(q)
    assert a_tokens == tokenizer.count(a)
    assert total == q_tokens + a_tokens
    assert communication_tokens("", "", tokenizer) == (0, 0, 0)
    # JSON wrappers/role tags are not counted by the caller: the function only
    # ever receives the raw question and answer strings.
    wrapped = tokenizer.count('{"question": "x", "answer": "y"}')
    assert communication_tokens("x", "y", tokenizer)[2] == 2 < wrapped
