"""Yield / sample / token / USD projection and pre-run gate."""
from __future__ import annotations

import math

import pytest

from mas_labeling.config import load_config
from mas_labeling.projection import (
    PriceProfile,
    ProjectionInputs,
    TokenProfile,
    projection,
    projection_from_config,
)

from support import ROOT


def _inputs(**overrides) -> ProjectionInputs:
    base = dict(
        k=10,
        n_candidates=8,
        m_eff=3.0,
        d_max=4,
        b_root=1200,
        roots_total=1,
        eval_fraction=0.0,
        target_pairs=1,
        price=PriceProfile(0.0, 0.0),
    )
    base.update(overrides)
    return ProjectionInputs(**base)


def test_required_full_tree_formula_k10_n8_m3_d4():
    proj = projection(_inputs())
    per_root = proj["per_root"]
    assert per_root["expanded_nodes_ideal"] == pytest.approx(13.0)
    assert per_root["expanded_nodes_used"] == pytest.approx(13.0)
    assert per_root["budget_clipped"] is False
    assert per_root["solver_samples"] == pytest.approx(1170.0)
    assert per_root["solver_only_samples"] == 1170.0
    assert per_root["screening_samples"] == 0.0
    assert per_root["pairs_after_dedup"] == pytest.approx(39.0)
    assert per_root["terminal_paths"] == pytest.approx(27.0)
    assert per_root["sample_unit_cost"] == 90
    assert proj["totals"]["n_pairs"] == pytest.approx(39.0)
    assert proj["totals"]["n_traces"] == pytest.approx(27.0)
    assert proj["totals"]["solver_samples"] == pytest.approx(1170.0)
    assert proj["verdict"] == "PASS_ANALYTIC"
    assert proj["target"]["met"] is True

    # Required equations explicitly:
    #   expanded_nodes/root = (M^(D-1) - 1)/(M - 1)
    #   samples/root        = expanded_nodes * K * (N + 1)
    #   pairs/root          = M * expanded_nodes
    #   paths/root          = M^(D-1)
    m, d = 3, 4
    nodes = (m ** (d - 1) - 1) / (m - 1)
    assert nodes == 13
    assert nodes * 10 * (8 + 1) == 1170
    assert m * nodes == 39
    assert m ** (d - 1) == 27


def test_full_tree_formula_k10_n8_m3_d5_requires_bigger_budget():
    proj = projection(_inputs(d_max=5, b_root=3600))
    per_root = proj["per_root"]
    assert per_root["expanded_nodes_used"] == pytest.approx(40.0)
    assert per_root["solver_samples"] == pytest.approx(3600.0)
    assert per_root["pairs_after_dedup"] == pytest.approx(120.0)
    assert per_root["terminal_paths"] == pytest.approx(81.0)
    assert per_root["budget_clipped"] is False


def test_budget_clips_nodes_and_traces_follow_realized_tree():
    proj = projection(_inputs(m_eff=3.0, d_max=5, b_root=1200))
    per_root = proj["per_root"]
    assert per_root["expanded_nodes_ideal"] == pytest.approx(40.0)
    assert per_root["budget_cap_nodes"] == 13
    assert per_root["expanded_nodes_used"] == pytest.approx(13.0)
    assert per_root["budget_clipped"] is True
    assert per_root["solver_samples"] == pytest.approx(1170.0)
    assert per_root["solver_samples"] <= 1200
    assert per_root["pairs_after_dedup"] == pytest.approx(39.0)
    # Realized terminal paths = 1 + (M - 1) * I; full-depth 3^4 is not reached.
    assert per_root["terminal_paths"] == pytest.approx(27.0)
    assert per_root["full_depth_paths"] is None


def test_m_eff_one_gives_chain_tree():
    proj = projection(_inputs(m_eff=1.0, d_max=4, b_root=1200))
    per_root = proj["per_root"]
    assert per_root["expanded_nodes_ideal"] == 3.0
    assert per_root["pairs_after_dedup"] == 3.0
    assert per_root["terminal_paths"] == 1.0
    assert per_root["solver_samples"] == 270.0
    assert per_root["full_depth_paths"] == pytest.approx(1.0)


def test_zero_budget_blocks_all_expansion():
    proj = projection(_inputs(b_root=0))
    assert proj["per_root"]["expanded_nodes_used"] == 0.0
    assert proj["totals"]["n_pairs"] == 0.0
    assert proj["verdict"] == "INSUFFICIENT"
    assert proj["target"]["met"] is False


def test_screening_overhead_charged_to_budget_and_tokens():
    plain = projection(_inputs(m_eff=1.5, d_max=6, b_root=1200))
    screened = projection(
        _inputs(m_eff=1.5, d_max=6, b_root=1200, screening_k_per_node=10, price=PriceProfile(1.0, 2.0))
    )
    assert plain["per_root"]["sample_unit_cost"] == 90
    assert screened["per_root"]["sample_unit_cost"] == 100
    assert screened["per_root"]["budget_cap_nodes"] == 12
    assert screened["per_root"]["expanded_nodes_used"] == 12.0
    assert screened["per_root"]["solver_only_samples"] == 1080.0
    assert screened["per_root"]["screening_samples"] == 120.0
    assert screened["per_root"]["solver_samples"] == 1200.0
    assert screened["totals"]["solver_samples"] == 1200.0
    assert screened["totals"]["screening_samples"] == 120.0
    assert screened["per_root"]["pairs_after_dedup"] == 18.0
    # overlay/screening calls are costed too (1200 calls vs 1080 solver-only)
    plain_costly = projection(_inputs(m_eff=1.5, d_max=6, b_root=1200, price=PriceProfile(1.0, 2.0)))
    assert screened["totals"]["labeling_usd"] > plain_costly["totals"]["labeling_usd"]


def test_projection_across_actual_frozen_train_count():
    # Frozen split counts override roots_total * (1 - eval_fraction).
    proj = projection(
        _inputs(
            m_eff=3.0,
            d_max=4,
            b_root=1200,
            roots_total=321,
            roots_train=257,
            roots_eval=64,
            target_pairs=10_000,
        )
    )
    assert proj["roots_train"] == 257
    assert proj["totals"]["n_pairs"] == pytest.approx(10_023.0)
    assert proj["totals"]["n_traces"] == pytest.approx(6_939.0)
    assert proj["totals"]["solver_samples"] == pytest.approx(300_690.0)
    assert proj["verdict"] == "PASS_ANALYTIC"
    assert proj["target"]["met"] is True
    assert proj["target"]["min_m_eff_for_target"] == pytest.approx(2.9974, abs=1e-4)
    with pytest.raises(ValueError):
        projection(_inputs(roots_total=321, roots_train=257, roots_eval=63))


def test_verdict_insufficient_and_budget_exceeded():
    # 664 roots, literal defaults, M_eff=1.5 -> 8,092.5 pairs < 10,000.
    proj = projection(
        _inputs(
            m_eff=1.5,
            d_max=5,
            b_root=1200,
            roots_total=830,
            eval_fraction=0.2,
            target_pairs=10_000,
        )
    )
    assert proj["roots_train"] == 664
    assert proj["totals"]["n_pairs"] == pytest.approx(8_092.5)
    assert proj["verdict"] == "INSUFFICIENT"
    assert proj["target"]["met"] is False
    assert proj["target"]["deficit_pairs"] == pytest.approx(1_907.5)
    assert proj["target"]["extra_roots_needed"] == 157
    assert proj["target"]["min_m_eff_for_target"] == pytest.approx(1.6088, abs=1e-3)
    assert "insufficient" in proj["reason"].lower() or "projected n_pairs" in proj["reason"]

    # Same tree but an explicit sample cap lower than needed -> BUDGET_EXCEEDED.
    over = projection(
        _inputs(
            m_eff=1.5,
            d_max=5,
            b_root=1200,
            roots_total=830,
            eval_fraction=0.2,
            target_pairs=5_000,
            max_total_samples=100_000,
            max_labeling_usd=1.0,
            price=PriceProfile(1.0, 1.0),
        )
    )
    assert over["target"]["met"] is True
    assert over["verdict"] == "BUDGET_EXCEEDED"
    assert len(over["budget"]["violations"]) == 2

    # Both insufficient AND over budget -> INSUFFICIENT takes precedence, reason lists both.
    both = projection(
        _inputs(
            m_eff=1.5,
            d_max=5,
            b_root=1200,
            roots_total=830,
            eval_fraction=0.2,
            target_pairs=10_000,
            max_total_samples=10_000,
        )
    )
    assert both["verdict"] == "INSUFFICIENT"
    assert "exceed cap" in both["reason"]


def test_dedup_retention_and_per_root_quota():
    proj = projection(_inputs(dedup_retention=0.8))
    assert proj["per_root"]["pairs_raw"] == pytest.approx(39.0)
    assert proj["per_root"]["pairs_after_dedup"] == pytest.approx(31.2)
    assert proj["totals"]["n_pairs"] == pytest.approx(31.2)
    # Quota clips pairs per root but not terminal trace paths.
    capped = projection(_inputs(max_pairs_per_root=20))
    assert capped["per_root"]["pairs_raw"] == pytest.approx(39.0)
    assert capped["per_root"]["pairs_after_dedup"] == pytest.approx(20.0)
    assert capped["per_root"]["terminal_paths"] == pytest.approx(27.0)
    assert capped["totals"]["n_pairs"] == pytest.approx(20.0)


def test_token_and_usd_projection_uses_supplied_profile():
    tp = TokenProfile(
        solver_input=1000,
        solver_output=100,
        generation_input_per_candidate=2000,
        generation_output_per_candidate=200,
        retry_factor=2.0,
    )
    proj = projection(
        _inputs(
            roots_total=1,
            eval_fraction=0.0,
            max_total_samples=None,
            token_profile=tp,
            price=PriceProfile(1.0, 2.0),
        )
    )
    # 13 expanded nodes: 1170 solver calls, 13*8=104 generation calls.
    exp_in = 2.0 * (1170 * 1000 + 104 * 2000)
    exp_out = 2.0 * (1170 * 100 + 104 * 200)
    assert proj["totals"]["labeling_input_tokens"] == pytest.approx(exp_in)
    assert proj["totals"]["labeling_output_tokens"] == pytest.approx(exp_out)
    expected_usd = exp_in / 1e6 * 1.0 + exp_out / 1e6 * 2.0
    assert proj["totals"]["labeling_usd"] == pytest.approx(expected_usd)
    assert proj["totals"]["cost_per_pair_usd"] == pytest.approx(expected_usd / 39.0)


def test_invalid_projection_inputs_raise():
    with pytest.raises(ValueError):
        projection(_inputs(m_eff=0.9))
    with pytest.raises(ValueError):
        projection(_inputs(d_max=1))
    with pytest.raises(ValueError):
        projection(_inputs(k=0))
    with pytest.raises(ValueError):
        projection(_inputs(n_candidates=0))
    with pytest.raises(ValueError):
        projection(_inputs(b_root=-1))
    with pytest.raises(ValueError):
        projection(_inputs(eval_fraction=1.0))


# -------------------------------------------------- shipped configs (gate)
def _proj(config_name: str, *, data: bool = False, roots_total: int | None = None) -> dict:
    config = load_config(ROOT / "configs" / config_name)
    if data:
        from mas_labeling.data import load_prepared_dataset

        directory = ROOT / "data" / ("mock_smoke" if "smoke" in config_name else "mock_load")
        _roots, _golds, manifest = load_prepared_dataset(directory)
        return projection_from_config(
            config,
            roots_total=int(manifest["roots_total"]),
            roots_train=int(manifest["train_count"]),
            roots_eval=int(manifest["eval_count"]),
        )
    return projection_from_config(config, roots_total=roots_total)


def test_shipped_browsecomp_strict_a100_route_passes_at_12948_pairs():
    proj = _proj("browsecomp_strict_a100.yaml", roots_total=830)
    assert proj["verdict"] == "PASS_ANALYTIC"
    assert proj["roots_train"] == 664 and proj["roots_eval"] == 166
    assert proj["inputs"]["d_max"] == 6
    assert proj["inputs"]["m_eff"] == 1.5
    assert proj["inputs"]["b_root"] == 1200
    per_root = proj["per_root"]
    assert per_root["expanded_nodes_ideal"] == pytest.approx(13.1875)
    assert per_root["budget_clipped"] is True
    assert per_root["expanded_nodes_used"] == pytest.approx(13.0)
    assert per_root["pairs_after_dedup"] == pytest.approx(19.5)
    assert per_root["terminal_paths"] == pytest.approx(7.5)
    totals = proj["totals"]
    assert totals["n_pairs"] == pytest.approx(12_948.0)
    assert totals["n_traces"] == pytest.approx(4_980.0)
    assert totals["solver_samples"] == pytest.approx(776_880.0)
    assert totals["labeling_input_tokens"] == pytest.approx(2_037_152_000.0)
    assert totals["labeling_output_tokens"] == pytest.approx(281_403_200.0)
    assert totals["labeling_usd"] == pytest.approx(293.76, abs=0.01)
    assert totals["cost_per_pair_usd"] == pytest.approx(0.0227, abs=1e-4)
    assert proj["target"]["met"] is True


def test_shipped_d5_reference_route_is_insufficient_and_escalated():
    proj = _proj("browsecomp_strict_D5_reference.yaml", roots_total=830)
    assert proj["verdict"] == "INSUFFICIENT"
    assert proj["target"]["met"] is False
    assert proj["totals"]["n_pairs"] == pytest.approx(8_092.5)
    assert proj["totals"]["n_traces"] == pytest.approx(3_361.5)
    assert proj["totals"]["solver_samples"] == pytest.approx(485_550.0)
    assert proj["target"]["extra_roots_needed"] == 157
    assert proj["target"]["roots_needed"] == 821


def test_shipped_accuracy_first_route_passes_with_separate_gate_mode():
    proj = _proj("browsecomp_accuracy_first.yaml", roots_total=830)
    config = load_config(ROOT / "configs" / "browsecomp_accuracy_first.yaml")
    assert config.sampling.gate_mode == "accuracy_first"
    assert proj["verdict"] == "PASS_ANALYTIC"
    assert proj["inputs"]["d_max"] == 5
    assert proj["inputs"]["m_eff"] == 2.0
    assert proj["per_root"]["expanded_nodes_used"] == pytest.approx(15.0)
    assert proj["totals"]["n_pairs"] == pytest.approx(19_920.0)
    assert proj["totals"]["n_traces"] == pytest.approx(10_624.0)
    assert proj["totals"]["solver_samples"] == pytest.approx(896_400.0)
    assert proj["totals"]["labeling_usd"] == pytest.approx(338.96, abs=0.01)


def test_shipped_screen_cascade_route_counts_screening_samples():
    proj = _proj("browsecomp_screen_cascade.yaml", roots_total=830)
    assert proj["inputs"]["screening_k_per_node"] == 10
    assert proj["verdict"] == "PASS_ANALYTIC"
    assert proj["per_root"]["sample_unit_cost"] == 100
    assert proj["per_root"]["expanded_nodes_used"] == pytest.approx(12.0)
    assert proj["totals"]["solver_samples"] == pytest.approx(796_800.0)
    assert proj["totals"]["screening_samples"] == pytest.approx(79_680.0)
    assert proj["totals"]["n_pairs"] == pytest.approx(11_952.0)
    assert proj["totals"]["n_traces"] == pytest.approx(4_648.0)


def test_mock_load_config_projection_matches_dataset_split():
    proj = _proj("mock_load.yaml", data=True)
    assert proj["roots_train"] == 257 and proj["roots_eval"] == 64
    assert proj["per_root"]["expanded_nodes_used"] == pytest.approx(13.0)
    assert proj["totals"]["n_pairs"] == pytest.approx(10_023.0)
    assert proj["totals"]["n_traces"] == pytest.approx(6_939.0)
    assert proj["totals"]["solver_samples"] == pytest.approx(300_690.0)
    assert proj["verdict"] == "PASS_ANALYTIC"
    # root's price profile is zero for the mock, so USD is zero
    assert proj["totals"]["labeling_usd"] == 0.0
