"""Strict tree controller traps and invariants (end-to-end with MockLLM)."""
from __future__ import annotations

import json
import sqlite3

import pytest

from mas_labeling.data import generate_mock_dataset, load_prepared_dataset
from mas_labeling.export import iter_shard_records, load_export_manifest
from mas_labeling.llm import MockLLM, LLMResponse
from mas_labeling.runner import ProjectionGateError, run_pipeline
from mas_labeling.state import AgentState
from mas_labeling.storage import Storage

from support import SPLIT_SALT, make_config, make_mock_dataset, run_small


def _events(db_path, kind: str) -> list[dict]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM events WHERE kind=? ORDER BY rowid", (kind,)).fetchall()
        return [{**dict(r), "payload": json.loads(r["payload_json"])} for r in rows]
    finally:
        conn.close()


def _nodes(db_path, root_uid: str | None = None) -> list[dict]:
    storage = Storage(db_path)
    try:
        roots = [root_uid] if root_uid else [r["root_uid"] for r in storage.list_roots(split="train")]
        out: list[dict] = []
        for uid in roots:
            out.extend(storage.all_nodes_for_root(uid))
        return out
    finally:
        storage.close()


def _model_calls(db_path) -> dict[str, int]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return {
            str(role): int(count)
            for role, count in conn.execute(
                "SELECT role, COUNT(*) FROM model_calls GROUP BY role"
            ).fetchall()
        }
    finally:
        conn.close()


# --------------------------------------------------- exact call count & tree
def test_exact_tree_and_exactly_k_plus_nk_solver_calls_per_expanded_node(tmp_path):
    # K=4, N=3, D=2, M_max=2, B large. Baseline n_pre=2, post n_post=3:
    # p_pre=0.5 -> p_post=0.7, Delta-I = 0.125 bits >= 0.05 -> all pass.
    sampling = {"K": 4, "N": 3, "D_max": 2, "M_max": 2, "B": 1200}
    mock_options = {"record_calls": True, "correct_by_turn": [2, 3, 4, 4, 4]}
    out = run_small(tmp_path, n_roots=5, sampling=sampling, mock_options=mock_options)
    report = out.report
    # 4 train roots; 1 expanded node per root; M=2 children are leaves at depth 2.
    assert report["n_pairs"] == 8
    assert report["n_traces"] == 8  # 2 leaves/root
    assert report["n_trees"] == 4
    assert report["samples"]["solver_samples_used"] == 4 * 4 * (3 + 1)  # 64
    assert report["nodes"]["expanded"] == 4
    assert report["nodes"]["stop_reason_counts"] == {"expanded": 4, "max_depth": 8}
    # Exactly K*(N+1) solver calls for the single expanded node of each root.
    assert len(mock_options) == 2  # (options dict untouched by pipeline)
    calls = _model_calls(out.db_path)
    assert calls["solver"] == 4 * 4 * (3 + 1)
    assert calls["orchestrator"] == 4 * 3
    assert calls["subagent"] == 4 * 3
    # No screening calls with cascade off.
    assert "screening" not in calls
    nodes = _nodes(out.db_path)
    expanded_nodes = [n for n in nodes if n["result"]["stats"]["expanded"]]
    assert len(expanded_nodes) == 4
    for node in expanded_nodes:
        result = node["result"]
        assert result["stats"]["solver_samples_used"] == 4 + 3 * 4 == 16
        assert result["stats"]["candidate_generations_attempted"] == 3
        assert result["stats"]["candidate_generations_valid"] == 3
        assert result["stats"]["candidate_passed"] == 3
        assert result["stats"]["candidate_selected"] == 2
        assert result["baseline"]["n_pre"] == 2
        assert len(result["candidates"]) == 3
        assert len(result["selected"]) == 2
        assert result["M"] == 2
        assert len(result["children"]) == 2
        assert len(result["sft_pairs"]) == 2
        assert result["stop_reason"] == "expanded"
    # Leaves at depth D_max=2 consume zero solver calls.
    leaf_nodes = [n for n in nodes if n["depth"] == 2]
    assert len(leaf_nodes) == 8
    for node in leaf_nodes:
        assert node["stop_reason"] == "max_depth"
        assert node["result"]["stats"]["solver_samples_used"] == 0
        assert node["result"]["baseline"] is None
        assert node["result"]["M"] == 0


# --------------------------------------------------------- immutable s_pre
def test_candidates_share_fixed_s_pre_and_child_state_equals_post_state(tmp_path):
    sampling = {"K": 4, "N": 3, "D_max": 2, "M_max": 2, "B": 1200}
    mock_options = {"record_calls": True, "correct_by_turn": [2, 3, 4, 4, 4]}
    out = run_small(tmp_path, n_roots=5, sampling=sampling, mock_options=mock_options)
    # Baseline and every candidate are generated against the root state hash.
    conn = sqlite3.connect(f"file:{out.db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        pairs = [dict(r) for r in conn.execute("SELECT * FROM pairs").fetchall()]
    finally:
        conn.close()
    assert len(pairs) == 8
    nodes = _nodes(out.db_path)
    leaf_by_id = {n["node_id"]: n for n in nodes if n["depth"] == 2}
    for pair in pairs:
        record = json.loads(pair["record_json"])
        state_pre = AgentState(**{"query": record["state_pre"]["task"]})
        # Root node state_pre is the bare task (no turns).
        assert record["state_pre"] == state_pre.as_public_dict()
        assert record["state_pre_hash"] == state_pre.state_hash()
        assert pair["state_hash_pre"] == state_pre.state_hash()
        expected_post = state_pre.extend(record["question"], record["answer"])
        assert record["state_post_hash"] == expected_post.state_hash()
        assert pair["state_hash_post"] == expected_post.state_hash()
        child = leaf_by_id[record["child_node_id"]]
        assert child["result"]["state_hash_pre"] == expected_post.state_hash()
        assert child["result"]["state_pre"] == expected_post.as_public_dict()
        assert child["result"]["state_pre"]["task"] == state_pre.query
        assert len(child["result"]["state_pre"]["dialog"]) == 1
        assert record["depth"] == 1 and record["child_depth"] == 2
    # Root node immutable state appears in every candidate record; all candidates'
    # state_pre_hash values are identical within a node.
    root_nodes = [n for n in nodes if n["depth"] == 1]
    for node in root_nodes:
        assert node["result"]["state_pre"]["dialog"] == []
        assert node["result"]["state_hash_pre"] == AgentState(query=node["result"]["state_pre"]["task"]).state_hash()

    # MockLLM recorded calls: all orchestrator calls for a given node share the
    # same state_hash; all solver baseline calls use turn_count=0 and post calls
    # use turn_count=1; no call metadata contains any gold answer.
    roots, golds, _ = load_prepared_dataset(out.data_dir)
    gold_values = {str(a) for g in golds for a in g["answers"]}
    gold_values |= {f"GOLD-{i:05d}" for i in range(5)}
    # Note: mock LLM stores its own oracle call records only inside the
    # in-process instance, which run_pipeline does not return; inspect DB pair
    # records and prompts instead: the assembled SFT/export records never
    # contain any gold answer.
    for record in iter_shard_records(out.export_dir, "sft_pairs"):
        blob = json.dumps(record, ensure_ascii=False)
        for gold in gold_values:
            assert gold not in blob


def test_child_baseline_inherits_parent_candidate_n_post_without_resampling(tmp_path):
    # K=4, N=3, D=3, M=2: root n_pre=2 -> n_post=3; depth-2 children inherit
    # n_pre=3 from the parent candidate and spend only K*N=12 new solver
    # samples each (root spends K + K*N = 16).
    sampling = {"K": 4, "N": 3, "D_max": 3, "M_max": 2, "B": 1200}
    mock_options = {"correct_by_turn": [2, 3, 4, 4, 4]}
    out = run_small(tmp_path, n_roots=5, sampling=sampling, mock_options=mock_options)
    assert out.report["samples"]["solver_samples_used"] == 4 * (16 + 2 * 12)
    assert _model_calls(out.db_path)["solver"] == 4 * (16 + 2 * 12)
    nodes = _nodes(out.db_path)
    roots = [n for n in nodes if n["depth"] == 1]
    children = [n for n in nodes if n["depth"] == 2]
    assert len(roots) == 4 and len(children) == 8
    for root_node in roots:
        res = root_node["result"]
        assert res["stats"]["baseline_source"] == "sampled_root"
        assert res["stats"]["baseline_inherited"] is False
        assert res["baseline"]["n_pre"] == 2
        assert res["stats"]["solver_samples_used"] == 16
        assert res["stats"]["cache_hits"] == 0
    for child in children:
        res = child["result"]
        assert res["stop_reason"] == "expanded"
        assert res["stats"]["baseline_source"] == "inherited_parent_post"
        assert res["stats"]["baseline_inherited"] is True
        assert res["stats"]["solver_samples_used"] == 12
        assert res["stats"]["cache_hits"] == 0
        # Inherited n_pre equals the parent candidate's n_post exactly.
        assert res["baseline"]["n_pre"] == 3
        parent = next(n for n in roots if n["node_id"] == child["parent_node_id"])
        parent_sel = next(
            c
            for c in parent["result"]["candidates"]
            if c["i"] == res["stats"]["inherited_candidate_idx"]
        )
        assert parent_sel["passed"] is True
        assert res["baseline"]["n_pre"] == parent_sel["n_post"]
        assert res["baseline"]["p_pre"] == pytest.approx(parent_sel["p_post"])


def test_exported_question_answer_never_receive_gold(tmp_path):
    out = run_small(tmp_path, n_roots=5)
    roots, golds, _ = load_prepared_dataset(out.data_dir)
    gold_by_uid = {str(g["root_uid"]): [str(a) for a in g["answers"]] for g in golds}
    dataset = out.data_dir.name  # noqa: F841
    # Every exported pair for root X must not contain X's gold answer text.
    checked = 0
    for record in iter_shard_records(out.export_dir, "sft_pairs"):
        own_gold = gold_by_uid.get(record["root_uid"], [])
        blob = json.dumps(
            {
                "question": record["question"],
                "answer": record["answer"],
                "state_pre": record["state_pre"],
                "generation": record["generation"],
            },
            ensure_ascii=False,
        )
        for gold in own_gold:
            assert gold not in record["question"]
            assert gold not in record["answer"]
            assert gold not in json.dumps(record["state_pre"], ensure_ascii=False)
            assert gold not in json.dumps(record["generation"], ensure_ascii=False)
        assert "gold" not in blob.lower()
        checked += 1
    assert checked == 24


# ------------------------------------------------------------ stop checks
def test_saturation_stop_spends_only_baseline_and_prunes(tmp_path):
    out = run_small(
        tmp_path,
        n_roots=5,
        sampling={"D_max": 2, "M_max": 2},
        mock_options={"correct_by_turn": [10, 10]},
    )
    report = out.report
    assert report["n_pairs"] == 0
    assert report["n_traces"] == 0
    assert report["n_trees"] == 4  # audit tree records still exported
    assert report["samples"]["solver_samples_used"] == 4 * 10
    assert report["nodes"]["stop_reason_counts"] == {"saturation": 4}
    assert report["nodes"]["branches_pruned"] == 4
    assert report["nodes"]["expanded"] == 0
    assert report["candidates"]["evaluated"] == 0
    calls = _model_calls(out.db_path)
    assert calls == {"solver": 40, "judge": 4}
    for node in _nodes(out.db_path):
        result = node["result"]
        assert node["stop_reason"] == "saturation"
        assert result["baseline"]["n_pre"] == 10
        assert result["baseline"]["p_pre"] == pytest.approx(10.5 / 11.0)
        assert result["candidates"] == []
        assert result["M"] == 0
        assert result["stats"]["solver_samples_used"] == 10
        assert result["stats"]["branches_pruned"] == 1
    manifest = load_export_manifest(out.export_dir)
    assert manifest["counts"]["n_pairs"] == 0
    assert manifest["counts"]["n_traces"] == 0
    assert manifest["counts"]["n_trees"] == 4


def test_low_baseline_event_and_no_feasible_post_math_stop(tmp_path):
    # Baseline n_pre=0 -> p_pre=0.5/11 < p_min (low_baseline event).  By
    # symmetry n_post=10 has the same variance (Delta-I = 0), so no n_post can
    # ever pass strict gates -> exact early stop before generating candidates.
    out = run_small(tmp_path, n_roots=5, mock_options={"correct_by_turn": [0, 10, 10]})
    report = out.report
    assert report["n_pairs"] == 0
    assert report["n_traces"] == 0
    assert report["nodes"]["stop_reason_counts"] == {"no_feasible_post": 4}
    assert report["nodes"]["low_baseline_nodes"] == 4
    assert report["nodes"]["branches_pruned"] == 4
    assert report["samples"]["solver_samples_used"] == 40  # baseline only
    assert _model_calls(out.db_path) == {"solver": 40, "judge": 4}
    low = _events(out.db_path, "low_baseline")
    assert len(low) == 4
    assert all(ev["payload"]["n_pre"] == 0 for ev in low)
    assert all(ev["payload"]["p_min"] == 0.6 for ev in low)
    for node in _nodes(out.db_path):
        result = node["result"]
        assert node["stop_reason"] == "no_feasible_post"
        assert result["baseline"]["n_pre"] == 0
        assert result["baseline"]["p_pre"] == pytest.approx(0.5 / 11.0)
        assert result["baseline"]["var_pre"] > 0
        assert result["candidates"] == []
        assert result["stats"]["low_baseline"] is True
        assert result["stats"]["expanded"] is False
        assert result["stats"]["solver_samples_used"] == 10


def test_early_stop_can_be_disabled_and_no_passing_candidates_prunes(tmp_path):
    # Baseline n_pre=0, candidates n_post=10: accuracy up and >= p_min, but
    # Delta-I = 0 (symmetric variance) -> strict rejects them all -> none_passed.
    sampling = {"early_stop_infeasible": False, "D_max": 2, "M_max": 2}
    out = run_small(
        tmp_path,
        n_roots=5,
        sampling=sampling,
        mock_options={"correct_by_turn": [0, 10, 10]},
    )
    report = out.report
    assert report["n_pairs"] == 0
    assert report["nodes"]["stop_reason_counts"] == {"none_passed": 4}
    assert report["nodes"]["branches_pruned"] == 4
    assert report["samples"]["solver_samples_used"] == 4 * (10 + 8 * 10)  # 360
    assert _model_calls(out.db_path)["solver"] == 360
    for node in _nodes(out.db_path):
        result = node["result"]
        assert node["stop_reason"] == "none_passed"
        assert len(result["candidates"]) == 8
        for cand in result["candidates"]:
            assert cand["passed"] is False
            assert cand["accuracy_up"] is True
            assert cand["p_min_ok"] is True
            assert cand["ig_ok"] is False
            assert cand["delta_I"] == pytest.approx(0.0, abs=1e-12)
            assert cand["n_post"] == 10
            assert cand["p_post"] == pytest.approx(10.5 / 11.0)
            assert cand["var_post"] > 0
        assert result["stats"]["branches_pruned"] == 1
        assert result["stats"]["candidate_passed"] == 0


def test_accuracy_first_passes_only_when_strict_ig_rejects(tmp_path):
    # K=10: baseline n_pre=6 (p=0.5909), post n_post=7 (p=0.6818, >= p_min).
    # Delta-I = 0.0781 bits.  With eps_ig=0.10 strict rejects (IG fails) while
    # accuracy_first accepts because accuracy+ p_min are met.
    sampling = {"eps_ig": 0.10, "D_max": 2, "M_max": 2}
    mock_options = {"correct_by_turn": [6, 7, 7, 7]}
    strict = run_small(
        tmp_path, n_roots=5, sampling=sampling, mock_options=mock_options, name="strict"
    )
    assert strict.report["n_pairs"] == 0
    assert strict.report["nodes"]["stop_reason_counts"] == {"none_passed": 4}
    assert strict.report["samples"]["solver_samples_used"] == 4 * 90  # early stop sees n_post>=8 feasible
    acc = run_small(
        tmp_path,
        n_roots=5,
        sampling={**sampling, "gate_mode": "accuracy_first"},
        mock_options=mock_options,
        name="accuracy_first",
    )
    assert acc.report["n_pairs"] == 4 * 2
    assert acc.report["n_traces"] == 4 * 2
    assert acc.report["nodes"]["stop_reason_counts"] == {"expanded": 4, "max_depth": 8}
    for node in _nodes(acc.db_path):
        if node["result"]["stats"]["expanded"]:
            assert node["stop_reason"] == "expanded"
            for cand in node["result"]["candidates"]:
                assert cand["accuracy_up"] and cand["p_min_ok"] and not cand["ig_ok"]
                assert cand["strict_pass"] is False and cand["passed"] is True
                assert cand["delta_I"] == pytest.approx(0.0781, abs=1e-3)


# ----------------------------------------------------------- dedup & quota
def test_identical_candidates_are_deduped_before_selection(tmp_path):
    sampling = {"D_max": 2, "M_max": 3}
    out = run_small(
        tmp_path,
        n_roots=5,
        sampling=sampling,
        mock_options={"identical_candidates": True},
        name="identical",
    )
    report = out.report
    # 8 candidates pass gates but all are identical -> 1 selected per root.
    assert report["n_pairs"] == 4
    assert report["n_traces"] == 4
    assert report["candidates"]["passed_gates"] == 4 * 8
    assert report["candidates"]["dedup_dropped"] == 4 * 7
    assert report["candidates"]["selected"] == 4
    for node in _nodes(out.db_path):
        if node["depth"] != 1:
            continue
        result = node["result"]
        assert result["stop_reason"] == "expanded"
        assert result["M"] == 1
        assert result["stats"]["candidate_passed"] == 8
        assert result["stats"]["candidate_dedup_dropped"] == 7
        assert len(result["children"]) == 1
        dup_flags = [c.get("dedup_duplicate", False) for c in result["candidates"]]
        assert sum(dup_flags) == 7


def test_all_deduped_along_lineage_prunes_child(tmp_path):
    sampling = {"D_max": 3, "M_max": 2}
    out = run_small(
        tmp_path,
        n_roots=5,
        sampling=sampling,
        mock_options={"identical_candidates": True},
        name="alldedup",
    )
    report = out.report
    # Depth 1 selects 1 pair; depth 2 spends one full round (its candidates
    # pass the gates but are all duplicates of the lineage), then prunes.
    assert report["n_pairs"] == 4
    assert report["n_traces"] == 4
    assert report["nodes"]["stop_reason_counts"] == {
        "expanded": 4,
        "all_deduped": 4,
    }
    assert report["nodes"]["branches_pruned"] == 4
    assert report["nodes"]["expanded"] == 8  # depth-1 + depth-2 sampled rounds
    # Root: K baseline + K*N post = 90.  Depth 2 inherits its baseline from the
    # parent candidate's n_post, so it costs only K*N = 80 new solver samples.
    assert report["samples"]["solver_samples_used"] == 4 * (90 + 80)
    for node in _nodes(out.db_path):
        result = node["result"]
        if node["depth"] == 1:
            assert node["stop_reason"] == "expanded" and result["M"] == 1
        else:
            assert node["depth"] == 2
            assert node["stop_reason"] == "all_deduped"
            assert result["M"] == 0
            assert result["stats"]["candidate_passed"] == 8
            assert result["stats"]["candidate_dedup_dropped"] == 8
            assert result["stats"]["branches_pruned"] == 1


def test_per_root_quota_caps_m_and_stops_at_quota_reached(tmp_path):
    # Quota=1: root selects 1 despite M_max=2; child depth 2 finds quota=0.
    sampling = {"D_max": 3, "M_max": 2}
    out = run_small(
        tmp_path, n_roots=5, sampling=sampling, dedup={"max_pairs_per_root": 1}
    )
    report = out.report
    assert report["n_pairs"] == 4
    assert report["n_traces"] == 4
    assert report["nodes"]["quota_limited_nodes"] == 8
    assert report["nodes"]["stop_reason_counts"] == {
        "expanded": 4,
        "quota_reached": 4,
    }
    for node in _nodes(out.db_path):
        result = node["result"]
        if node["depth"] == 1:
            assert node["stop_reason"] == "expanded"
            assert result["M"] == 1
            assert result["stats"]["m_cap"] == 1
            assert result["stats"]["quota_left"] == 1
        else:
            assert node["depth"] == 2
            assert node["stop_reason"] == "quota_reached"
            assert result["M"] == 0
            assert result["stats"]["m_cap"] == 0
            assert result["stats"]["quota_left"] == 0
            assert result["stats"]["quota_limited"] is True
            assert result["stats"]["branches_pruned"] == 1
    # Never more than the quota per root in the DB.
    conn = sqlite3.connect(f"file:{out.db_path}?mode=ro", uri=True)
    try:
        counts = conn.execute("SELECT root_uid, COUNT(*) FROM pairs GROUP BY root_uid").fetchall()
    finally:
        conn.close()
    assert all(count == 1 for _uid, count in counts)


# --------------------------------------------------------------- budget
def test_per_root_budget_exhausted_stops_without_partial_spend(tmp_path):
    # K=4, N=3 -> root costs 16 (K baseline + K*N post); an inherited child
    # costs 12 (no baseline resampling).  B=20 covers the root (16) but not a
    # child (12) from remaining 4.
    sampling = {"K": 4, "N": 3, "D_max": 3, "M_max": 1, "B": 20}
    out = run_small(
        tmp_path,
        n_roots=5,
        sampling=sampling,
        mock_options={"correct_by_turn": [2, 3, 4, 4, 4]},
    )
    report = out.report
    # Root expanded with M_max=1 -> one selected pair per root; its child at
    # depth 2 cannot reserve 12 from remaining 4 -> budget_exhausted, 0 samples.
    assert report["n_pairs"] == 4
    assert report["n_traces"] == 4
    assert report["samples"]["solver_samples_used"] == 4 * 16
    assert report["nodes"]["stop_reason_counts"] == {
        "expanded": 4,
        "budget_exhausted": 4,
    }
    assert report["nodes"]["baselined"] == 4  # budget_exhausted has no baseline
    for node in _nodes(out.db_path):
        result = node["result"]
        if node["depth"] == 1:
            assert node["stop_reason"] == "expanded"
            assert result["M"] == 1
        else:
            assert node["depth"] == 2
            assert node["stop_reason"] == "budget_exhausted"
            assert result["baseline"] is None
            assert result["candidates"] == []
            assert result["stats"]["solver_samples_used"] == 0
            assert result["stats"]["branches_pruned"] == 0
            assert "root_budget" in result["stats"]["budget_reason"]


def test_budget_below_one_node_unit_yields_zero_pairs(tmp_path):
    sampling = {"K": 4, "N": 3, "D_max": 2, "M_max": 2, "B": 15}
    out = run_small(
        tmp_path,
        n_roots=5,
        sampling=sampling,
        mock_options={"correct_by_turn": [2, 3, 4, 4, 4]},
    )
    report = out.report
    assert report["n_pairs"] == 0
    assert report["n_traces"] == 0
    assert report["samples"]["solver_samples_used"] == 0
    assert report["nodes"]["stop_reason_counts"] == {"budget_exhausted": 4}
    assert report["nodes"]["expanded"] == 0


def test_budget_aware_m_cap_limits_width_under_pressure(tmp_path):
    # D=3, M_max=3, K=4, N=3: root costs 16 (baseline 4 + 3*4 post); every
    # inherited non-root round costs K*N = 12 (no baseline resampling).
    # B=64 -> remaining after root = 48 -> affordable = 48 // 12 = 4 -> cap 3.
    # With B=48 -> remaining after root = 32 -> affordable = 32 // 12 = 2.
    mock_options = {"correct_by_turn": [2, 3, 4, 4, 4]}
    sampling = {"K": 4, "N": 3, "D_max": 3, "M_max": 3, "B": 64}
    wide = run_small(tmp_path, n_roots=5, sampling=sampling, mock_options=mock_options, name="b64")
    for node in _nodes(wide.db_path):
        if node["depth"] == 1:
            assert node["result"]["M"] == 3
            assert node["result"]["stats"]["m_cap"] == 3
    # Root 16 + three depth-2 children * 12 = 52 <= 64, all expand.
    assert wide.report["samples"]["solver_samples_used"] == 4 * 52
    assert wide.report["n_pairs"] == 4 * (3 + 3 * 3)

    sampling_tight = {**sampling, "B": 48}
    tight = run_small(
        tmp_path, n_roots=5, sampling=sampling_tight, mock_options=mock_options, name="b48"
    )
    for node in _nodes(tight.db_path):
        if node["depth"] == 1:
            assert node["result"]["M"] == 2
            assert node["result"]["stats"]["m_cap"] == 2
    # Root 16 + 2 children * 12 = 40 <= 48; at depth 2 each child's children
    # are max_depth leaves, so budget_aware_m_cap stays at 3 and each selects 3.
    assert tight.report["samples"]["solver_samples_used"] == 4 * 40
    assert tight.report["n_pairs"] == 4 * (2 + 2 * 3)
    assert tight.report["n_traces"] == 4 * 2 * 3
    assert tight.report["nodes"]["stop_reason_counts"]["max_depth"] == 4 * 2 * 3


def test_depth_schedule_limits_width_by_depth(tmp_path):
    sampling = {"D_max": 3, "M_max": 3, "m_depth_schedule": [2, 3]}
    out = run_small(tmp_path, n_roots=5, sampling=sampling, name="sched")
    for node in _nodes(out.db_path):
        if node["depth"] == 1:
            assert node["result"]["M"] == 2
        elif node["depth"] == 2:
            assert node["result"]["stats"]["expanded"] and node["result"]["M"] == 3
    # per root: root 2 pairs + 2 children * 3 = 8 pairs; 6 leaves -> 6 traces.
    assert out.report["n_pairs"] == 4 * 8
    assert out.report["n_traces"] == 4 * 6


def test_run_level_sample_cap_stops_and_requeues_root(tmp_path):
    # max_solver_samples covers 1 root (90) plus part of the second node but the
    # second root's next full node reservation fails at the run level.
    run = {"max_solver_samples": 150, "workers": 1}
    sampling = {"D_max": 2, "M_max": 2}
    out = run_small(tmp_path, n_roots=5, sampling=sampling, run=run, name="runcap")
    # 150 samples allows root 1 (90) + node at depth 2 is max_depth; root 2
    # would need 90 but 60 remain -> run budget stop; root 2 is requeued, not a
    # false budget_exhausted checkpoint.
    assert out.report["samples"]["solver_samples_used"] == 90
    assert out.report["n_pairs"] == 2
    assert out.report["roots"]["done"] == 1
    assert out.report["roots"]["queued"] >= 1
    assert out.report["nodes"]["stop_reason_counts"] == {"expanded": 1, "max_depth": 2}
    ev = _events(out.db_path, "sample_budget_exhausted")
    assert len(ev) == 1
    assert "run_budget" in ev[0]["payload"]["reason"]
    conn = sqlite3.connect(f"file:{out.db_path}?mode=ro", uri=True)
    try:
        statuses = dict(conn.execute("SELECT status, COUNT(*) FROM roots GROUP BY status").fetchall())
    finally:
        conn.close()
    assert statuses.get("done") == 1 and statuses.get("queued", 0) >= 1


# ------------------------------------------------------- candidate failure
def test_format_retry_and_failed_candidate_are_handled(tmp_path, monkeypatch):
    # A wrapper that returns invalid JSON once for orchestrator candidate 0 on
    # its first call, then delegates to MockLLM.  format_retries=1 recovers it.
    import mas_labeling.runner as runner_mod

    original = runner_mod.build_mock_llm
    state = {"broken": 0}

    class FlakyMock(MockLLM):
        async def generate(self, request):
            if request.role == "orchestrator" and request.sample_idx == 0 and state["broken"] == 0:
                state["broken"] += 1
                return LLMResponse(
                    text="not json at all",
                    prompt_tokens=5,
                    completion_tokens=2,
                    model=request.model,
                    provider="mock",
                )
            return await super().generate(request)

    def build(roots, golds, mock_options=None):
        base = original(roots, golds, mock_options=mock_options or {})
        clone = FlakyMock()
        clone.gold_by_query = base.gold_by_query
        clone.gold_by_root_uid = base.gold_by_root_uid
        return clone

    monkeypatch.setattr(runner_mod, "build_mock_llm", build)
    config = make_config(5, sampling={"D_max": 2, "M_max": 2}, run={"workers": 1})
    data = make_mock_dataset(tmp_path / "data", 5)
    result = run_pipeline(config, data_dir=data, run_dir=tmp_path / "runs" / "flaky", fresh=True)
    assert state["broken"] == 1
    # format retry succeeded: candidate 0 still evaluated; full strict tree.
    assert result["report"]["n_pairs"] == 8
    assert result["report"]["n_traces"] == 8


def test_persistent_format_failure_marks_candidate_generation_failed(tmp_path, monkeypatch):
    import mas_labeling.runner as runner_mod

    original = runner_mod.build_mock_llm

    class BrokenOrch(MockLLM):
        async def generate(self, request):
            if request.role == "orchestrator" and request.sample_idx == 0:
                return LLMResponse(
                    text="still not json",
                    prompt_tokens=5,
                    completion_tokens=2,
                    model=request.model,
                    provider="mock",
                )
            return await super().generate(request)

    def build(roots, golds, mock_options=None):
        base = original(roots, golds, mock_options=mock_options or {})
        clone = BrokenOrch()
        clone.gold_by_query = base.gold_by_query
        clone.gold_by_root_uid = base.gold_by_root_uid
        return clone

    monkeypatch.setattr(runner_mod, "build_mock_llm", build)
    config = make_config(5, sampling={"D_max": 2, "M_max": 2}, run={"workers": 1})
    data = make_mock_dataset(tmp_path / "data", 5)
    result = run_pipeline(config, data_dir=data, run_dir=tmp_path / "runs" / "broken", fresh=True)
    # 7 of 8 candidates valid per node -> M=2 still selected from the 7.
    assert result["report"]["n_pairs"] == 8
    assert result["report"]["candidates"]["evaluated"] == 7 * 4
    nodes = _nodes(result["db_path"])
    root_nodes = [n for n in nodes if n["depth"] == 1]
    for node in root_nodes:
        failed = [c for c in node["result"]["candidates"] if c["i"] == 0]
        assert len(failed) == 1
        assert failed[0]["passed"] is False
        assert failed[0]["status"] == "generation_failed"
        assert failed[0]["n_post"] is None
        assert failed[0]["tokens"] == 0
        assert node["result"]["stats"]["candidate_generations_attempted"] == 8
        assert node["result"]["stats"]["candidate_generations_valid"] == 7
        # Solver samples = baseline K + K per valid candidate (not per failed).
        assert node["result"]["stats"]["solver_samples_used"] == 10 + 7 * 10


# -------------------------------------------------------- optional cascade
def test_cascade_screen_prunes_low_screening_baseline_and_charges_samples(tmp_path):
    sampling = {"D_max": 2, "M_max": 2}
    cascade = {"mode": "screen", "screen_min_p_pre": 0.25}
    # Screening baseline n_pre=0 -> p=0.045 < 0.25 -> pruned after K calls;
    # strong solver is never called.
    mock_options = {"correct_by_turn": [10, 10], "screening_correct_by_turn": [0, 0]}
    out = run_small(
        tmp_path,
        n_roots=5,
        sampling=sampling,
        cascade=cascade,
        mock_options=mock_options,
        name="screenprune",
    )
    report = out.report
    assert report["n_pairs"] == 0
    assert report["nodes"]["stop_reason_counts"] == {"screened_out": 4}
    assert report["nodes"]["branches_pruned"] == 4
    # Screening calls are charged to the same sample budget; strong solver
    # samples are zero, so the charged budget is exactly the screening samples.
    assert report["samples"]["solver_samples_used"] == 4 * 10
    assert report["samples"]["solver_samples_nodes_sum"] == 0
    assert report["samples"]["screening_samples_used"] == 4 * 10
    calls = _model_calls(out.db_path)
    assert calls == {"screening": 40, "judge": 4}
    for node in _nodes(out.db_path):
        result = node["result"]
        assert node["stop_reason"] == "screened_out"
        assert result["baseline"] is None
        assert result["screening_baseline"]["n_pre"] == 0
        assert result["screening_baseline"]["p_pre"] == pytest.approx(0.5 / 11.0)
        assert result["stats"]["solver_samples_used"] == 0
        assert result["stats"]["screening_samples_used"] == 10
        assert result["screening_baseline"] is not None


def test_cascade_screen_keeps_node_and_recomputes_with_strong_solver(tmp_path):
    sampling = {"D_max": 2, "M_max": 2}
    cascade = {"mode": "screen", "screen_min_p_pre": 0.25}
    # Screening baseline n_pre=5 (p=0.5 >= 0.25) keeps the node; strong solver
    # then measures everything from scratch; exported pairs say nothing about
    # screening.
    mock_options = {
        "correct_by_turn": [5, 7, 8, 9, 10],
        "screening_correct_by_turn": [5, 5, 5],
    }
    out = run_small(
        tmp_path,
        n_roots=5,
        sampling=sampling,
        cascade=cascade,
        mock_options=mock_options,
        name="screenkeep",
    )
    report = out.report
    assert report["n_pairs"] == 8
    assert report["n_traces"] == 8
    # Per expanded node: 10 screening + 90 strong = 100 charged samples.
    assert report["samples"]["screening_samples_used"] == 4 * 10
    assert report["samples"]["solver_samples_nodes_sum"] == 4 * 90
    assert report["samples"]["solver_samples_used"] == 4 * 100
    calls = _model_calls(out.db_path)
    assert calls["screening"] == 4 * 10
    assert calls["solver"] == 4 * 90
    for node in _nodes(out.db_path):
        if node["depth"] == 1:
            result = node["result"]
            assert node["stop_reason"] == "expanded"
            assert result["screening_baseline"]["n_pre"] == 5
            assert result["baseline"]["n_pre"] == 5
            assert result["stats"]["screening_samples_used"] == 10
            assert result["stats"]["solver_samples_used"] == 90
            for cand in result["candidates"]:
                assert cand["n_post"] == 7  # strong solver post count, not screening
    for record in iter_shard_records(out.export_dir, "sft_pairs"):
        assert record["baseline"]["n_pre"] == 5
        assert record["post"]["n_post"] == 7
        assert "screening_baseline" not in record  # screening never feeds exported metrics
        metrics_blob = json.dumps(
            {
                "baseline": record["baseline"],
                "post": record["post"],
                "gates": record["gates"],
                "selection": record["selection"],
            }
        ).lower()
        assert "screening" not in metrics_blob


# ------------------------------------------- projection gate and split guard
def test_projection_gate_refuses_insufficient_run(tmp_path):
    # target_pairs far above what the small tree can project; require gate.
    config = make_config(
        5,
        sampling={"D_max": 2, "M_max": 2},
        run={"require_projection_pass": True},
        projection={"m_eff": 2.0},
        target_pairs=1000,
    )
    data = make_mock_dataset(tmp_path / "data", 5)
    with pytest.raises(ProjectionGateError) as exc:
        run_pipeline(config, data_dir=data, run_dir=tmp_path / "runs" / "gate", fresh=True)
    assert exc.value.projection["verdict"] == "INSUFFICIENT"
    # No run directory DB should be created when the gate refuses.
    assert not (tmp_path / "runs" / "gate" / "labeling.sqlite3").exists()


def test_projection_gate_can_be_overridden_explicitly_and_is_logged(tmp_path):
    config = make_config(
        5,
        sampling={"D_max": 2, "M_max": 2},
        run={"require_projection_pass": False},
        target_pairs=1000,
    )
    data = make_mock_dataset(tmp_path / "data", 5)
    result = run_pipeline(config, data_dir=data, run_dir=tmp_path / "runs" / "over", fresh=True)
    assert result["projection"]["verdict"] == "INSUFFICIENT"
    assert result["report"]["n_pairs"] == 8
    events = _events(tmp_path / "runs" / "over" / "labeling.sqlite3", "projection_gate_overridden")
    assert len(events) == 1
    assert events[0]["payload"]["verdict"] == "INSUFFICIENT"


def test_dataset_config_mismatch_rejected(tmp_path):
    config = make_config(7, sampling={"D_max": 2, "M_max": 2})
    data = make_mock_dataset(tmp_path / "data", 5)  # 5 roots, config says 7
    with pytest.raises(ValueError, match="roots_total"):
        run_pipeline(config, data_dir=data, run_dir=tmp_path / "runs" / "x", fresh=True)


def test_engine_refuses_labeling_non_train_root_directly(tmp_path):
    # Defense in depth: even if a caller hands the engine a non-train root, it refuses.
    import asyncio

    from mas_labeling.engine import LabelingEngine
    from mas_labeling.roles import PromptRegistry
    from mas_labeling.sampler import ClientPool, Sampler
    from mas_labeling.scorer import GoldRecord, Scorer
    from mas_labeling.tokenizer import SimpleTokenizer

    config = make_config(5, sampling={"D_max": 2, "M_max": 2})
    data = make_mock_dataset(tmp_path / "data", 5)
    roots, golds, _ = load_prepared_dataset(data)
    scorer = Scorer({str(g["root_uid"]): GoldRecord(str(g["root_uid"]), tuple(str(a) for a in g["answers"])) for g in golds})
    storage = Storage(tmp_path / "engine.sqlite3")
    mock = MockLLM(gold_by_query={str(r["query"]): "x" for r in roots})
    pool = ClientPool(config, mock_llm=mock)
    sampler = Sampler(config, storage, pool)
    engine = LabelingEngine(
        config=config,
        storage=storage,
        scorer=scorer,
        tokenizer=SimpleTokenizer(),
        prompts=PromptRegistry.load_default(),
        sampler=sampler,
        run_id="t",
    )
    eval_root = next(r for r in roots if r["split"] == "eval")
    with pytest.raises(ValueError, match="non-train"):
        asyncio.run(engine._process_root(eval_root))
    storage.close()


def _make_tool_engine(tmp_path, storage, corpus, tools):
    from mas_labeling.engine import LabelingEngine
    from mas_labeling.roles import PromptRegistry
    from mas_labeling.sampler import ClientPool, Sampler
    from mas_labeling.scorer import Scorer
    from mas_labeling.tokenizer import SimpleTokenizer

    config = make_config(5, tools=tools)
    pool = ClientPool(config, mock_llm=MockLLM())
    sampler = Sampler(config, storage, pool)
    return LabelingEngine(
        config=config,
        storage=storage,
        scorer=Scorer({}),
        tokenizer=SimpleTokenizer(),
        prompts=PromptRegistry.load_default(),
        sampler=sampler,
        corpus=corpus,
        run_id="t",
    )


def test_tool_cache_key_includes_every_tool_knob_and_normalizes_payload(tmp_path):
    from mas_labeling.corpus import SQLiteCorpus, build_corpus_db

    docs = [
        {
            "docid": "d1",
            "url": "https://example.invalid/1",
            "text": "The Apollo 11 mission landed on the Moon in 1969. Neil Armstrong commanded it.",
        },
        {
            "docid": "d2",
            "url": "https://example.invalid/2",
            "text": "Apollo 13 suffered an oxygen tank explosion and returned safely to Earth.",
        },
        {
            "docid": "d3",
            "url": "https://example.invalid/3",
            "text": "Marie Curie won Nobel Prizes in physics and chemistry.",
        },
    ]
    jsonl = tmp_path / "corpus.jsonl"
    jsonl.write_text("\n".join(json.dumps(doc) for doc in docs) + "\n", encoding="utf-8")
    db_path = tmp_path / "corpus.sqlite3"
    build_corpus_db(jsonl, db_path)
    storage = Storage(tmp_path / "toolcache.sqlite3")
    corpus = SQLiteCorpus(db_path)
    try:
        def run(tools, action, payload):
            engine = _make_tool_engine(tmp_path, storage, corpus, tools)
            return engine._execute_tool_cached(
                action, payload, root_uid="root", node_id="node"
            )

        base_tools = {
            "kind": "sqlite",
            "db_path": str(db_path),
            "top_k": 2,
            "max_top_k": 4,
            "snippet_chars": 120,
            "snippet_tokens": 10,
            "read_chars": 80,
            "min_read_chars": 20,
        }
        obs1, hit1 = run(base_tools, "search", {"query": "Apollo", "top_k": 99})
        assert hit1 is False and obs1["ok"] is True and obs1["top_k"] == 4
        # Identical normalized payload hits the cache even if raw top_k differs.
        obs2, hit2 = run(base_tools, "search", {"query": "Apollo", "top_k": 4})
        assert hit2 is True and obs2 == obs1

        read_obs, read_hit = run(
            base_tools, "read", {"docid": "d1", "offset": 0, "limit": 999}
        )
        assert read_hit is False and read_obs["limit"] == 80
        read_obs2, read_hit2 = run(
            base_tools, "read", {"docid": "d1", "offset": 0, "limit": 150}
        )
        assert read_hit2 is True and read_obs2 == read_obs

        # Every tool knob is in the cache key: with an unchanged normalized
        # payload, changing any one of them forces a miss.
        variants = [
            {"top_k": 3},
            {"max_top_k": 6},
            {"snippet_chars": 60},
            {"snippet_tokens": 4},
            {"max_search_terms": 1},
            {"flat_score_fanout": True},
            {"fanout_top_k": 16},
            {"flat_score_window": 3},
            {"flat_score_epsilon": 0.5},
            {"read_zero_offset_tail_chars": 20},
            {"read_chars": 100},
            {"min_read_chars": 30},
        ]
        read_keys = {"read_chars", "min_read_chars", "read_zero_offset_tail_chars"}
        for override in variants:
            tools = {**base_tools, **override}
            if set(override) & read_keys:
                action, payload = "read", {"docid": "d1", "offset": 0, "limit": 80}
            else:
                action, payload = "search", {"query": "Apollo", "top_k": 2}
            _, hit = run(tools, action, payload)
            assert hit is False, override

        # The original cache entries are still served after the variants ran.
        _, hit_again = run(base_tools, "search", {"query": "Apollo", "top_k": 4})
        assert hit_again is True
    finally:
        corpus.close()
        storage.close()


class _StubbornSearchLLM(MockLLM):
    """Subagent always searches at step 0 and refuses corrections `refuse` times."""

    def __init__(self, *, refuse: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.refuse = int(refuse)
        self.used: dict[tuple[str, int], int] = {}

    async def generate(self, request):
        if request.role == "subagent":
            meta = request.metadata
            key = (str(meta.get("state_hash", "")), int(meta.get("candidate_idx", 0)))
            tool_step = int(meta.get("tool_step", 0))
            used = self.used.get(key, 0)
            if tool_step == 0 or used < self.refuse:
                if tool_step >= 1:
                    self.used[key] = used + 1
                text = json.dumps(
                    {"action": "search", "query": "verified mock identifier", "top_k": 2}
                )
                return self._record(request, text, 1, 1)
        return await super().generate(request)


def test_finalize_grace_steps_controls_forced_final_budget(tmp_path, monkeypatch):
    from mas_labeling import runner as runner_mod
    from mas_labeling.corpus import build_corpus_db
    from mas_labeling.data import generate_mock_dataset

    data_dir = tmp_path / "grace_data"
    data_dir.mkdir()
    generate_mock_dataset(
        data_dir, n_roots=5, salt="test-split-v1", eval_fraction=0.2, make_corpus=True
    )
    build_corpus_db(data_dir / "corpus.jsonl", data_dir / "corpus.sqlite3")

    refuse = 2

    def build(roots, golds, mock_options=None):
        gold_map = {str(g["root_uid"]): list(g["answers"]) for g in golds}
        gold_by_query = {}
        gold_by_root_uid = {}
        for root in roots:
            answers = gold_map.get(str(root["root_uid"]))
            if answers:
                gold_by_query[str(root["query"])] = str(answers[0])
                gold_by_root_uid[str(root["root_uid"])] = [str(a) for a in answers]
        return _StubbornSearchLLM(
            refuse=refuse,
            gold_by_query=gold_by_query,
            gold_by_root_uid=gold_by_root_uid,
        )

    monkeypatch.setattr(runner_mod, "build_mock_llm", build)

    # max_tool_rounds=1 + grace=2 gives 3 steps: step 0 search, steps 1-2
    # refused corrections -> no forced-final answer -> candidate generation fails.
    short_cfg = make_config(
        5,
        sampling={"D_max": 2, "M_max": 2},
        tools={
            "kind": "sqlite",
            "db_path": str(data_dir / "corpus.sqlite3"),
            "max_tool_rounds": 1,
            "finalize_grace_steps": 2,
        },
        target_pairs=1,
    )
    short = run_pipeline(
        short_cfg, data_dir=data_dir, run_dir=tmp_path / "runs" / "grace2"
    )
    assert short["report"]["n_pairs"] == 0
    conn = sqlite3.connect(
        f"file:{tmp_path / 'runs' / 'grace2' / 'labeling.sqlite3'}?mode=ro", uri=True
    )
    try:
        result_json = conn.execute(
            "SELECT result_json FROM nodes WHERE depth = 1 LIMIT 1"
        ).fetchone()[0]
    finally:
        conn.close()
    node_result = json.loads(result_json)
    errors = [c.get("error") for c in node_result.get("candidates", [])]
    assert any("did not produce a final answer within the tool-call budget" in (e or "") for e in errors)

    # grace=3 gives 4 steps: one more forced-final turn -> the subagent answers.
    ok_cfg = make_config(
        5,
        sampling={"D_max": 2, "M_max": 2},
        tools={
            "kind": "sqlite",
            "db_path": str(data_dir / "corpus.sqlite3"),
            "max_tool_rounds": 1,
            "finalize_grace_steps": 3,
        },
        target_pairs=1,
    )
    ok = run_pipeline(ok_cfg, data_dir=data_dir, run_dir=tmp_path / "runs" / "grace3")
    assert ok["report"]["n_pairs"] == 8
