"""Atomic storage/budget/cache invariants and export/report contracts."""
from __future__ import annotations

import json
import sqlite3

import pytest

from mas_labeling.export import (
    export_content_hash,
    export_run,
    iter_shard_records,
    load_export_manifest,
)
from mas_labeling.report import build_report, render_report_markdown
from mas_labeling.storage import Storage
from mas_labeling.utils import utc_now

from support import make_mock_dataset, run_small


def _roots(n: int = 3) -> list[dict]:
    return [
        {
            "root_uid": f"r{i}",
            "origin_root_id": f"r{i}",
            "provider": "test",
            "query": f"Question {i}?",
            "corpus_id": "default",
            "lineage": [f"r{i}"],
            "split": "train",
        }
        for i in range(n)
    ]


def _pair(root_uid: str, node_id: str, idx: int = 0, pair_id: str | None = None) -> dict:
    pid = pair_id or f"pair-{root_uid}-{node_id}-{idx}"
    return {
        "pair_id": pid,
        "root_uid": root_uid,
        "node_id": node_id,
        "parent_node_id": None,
        "child_node_id": f"{node_id}-child-{idx}",
        "candidate_idx": idx,
        "depth": 1,
        "selection_order": idx,
        "question": f"Q{idx}?",
        "answer": f"A{idx}",
        "pair_hash": f"hash-{pid}",
        "state_hash_pre": "pre",
        "state_hash_post": "post",
        "metrics": {"p_post": 0.7},
        "record": {"pair_id": pid, "root_uid": root_uid, "question": f"Q{idx}?", "answer": f"A{idx}"},
    }


# ------------------------------------------------------------------ storage
def test_register_roots_shards_and_claim_isolation(tmp_path):
    storage = Storage(tmp_path / "db.sqlite3")
    try:
        assert storage.register_roots(_roots(3), shard_count=2) == 3
        counts = storage.root_status_counts()
        assert counts["train"] == {"queued": 3}
        assert storage.count_roots(split="train") == 3
        claimed0 = storage.claim_next_root(shard_index=0, worker_id="w@pid1@hosth", lease_seconds=30)
        claimed1 = storage.claim_next_root(shard_index=1, worker_id="w@pid1@hosth", lease_seconds=30)
        assert claimed0 is not None and claimed1 is not None
        assert claimed0["shard"] == 0 and claimed1["shard"] == 1
        assert claimed0["root_uid"] != claimed1["root_uid"]
        assert storage.claim_next_root(shard_index=0, worker_id="w2@pid2@hosth", lease_seconds=30) is None
        # Renew + mark done.
        uid = claimed0["root_uid"]
        assert storage.renew_lease(uid, "w@pid1@hosth", 30) is True
        assert storage.renew_lease(uid, "someone-else", 30) is False
        assert storage.mark_root_done(uid, "w@pid1@hosth") is True
        assert storage.get_root(uid)["status"] == "done"
        # Release the other root back to the queue without counting an error.
        uid1 = claimed1["root_uid"]
        storage.release_root(uid1, worker_id="w@pid1@hosth", error="preempted")
        assert storage.get_root(uid1)["status"] == "queued"
        # register_roots is idempotent on resume (does not reset done roots).
        storage.register_roots(_roots(3), shard_count=2)
        assert storage.get_root(uid)["status"] == "done"
    finally:
        storage.close()


def test_atomic_node_budget_reservation_and_commit(tmp_path):
    storage = Storage(tmp_path / "db.sqlite3")
    try:
        storage.register_roots(_roots(2), shard_count=1)
        # Node unit 90, B=120: n1 reserves 90; n2 cannot reserve a second 90.
        ok, reason = storage.reserve_node_budget(root_uid="r0", node_id="n1", amount=90, b_root=120)
        assert (ok, reason) == (True, "reserved")
        # Idempotent retry while pending returns success without double-charging.
        assert storage.reserve_node_budget(root_uid="r0", node_id="n1", amount=90, b_root=120) == (
            True,
            "existing_reservation",
        )
        assert storage.budget_totals() == {"samples_used": 0, "samples_pending": 90}
        assert storage.samples_used_for_root("r0") == 0
        ok, reason = storage.reserve_node_budget(root_uid="r0", node_id="n2", amount=90, b_root=120)
        assert ok is False and reason.startswith("root_budget: remaining=30 < 90")
        # Commit actual 90 and 2 pairs (idempotent on retry).
        storage.commit_node(
            root_uid="r0",
            node_id="n1",
            parent_node_id=None,
            depth=1,
            stop_reason="expanded",
            result={"node_id": "n1", "M": 2},
            pairs=[_pair("r0", "n1", 0), _pair("r0", "n1", 1)],
            actual_solver_samples=90,
        )
        assert storage.budget_totals() == {"samples_used": 90, "samples_pending": 0}
        assert storage.samples_used_for_root("r0") == 90
        assert storage.count_pairs_for_root("r0") == 2
        # n2 cannot start now: remaining budget 30 < 90.
        assert storage.reserve_node_budget(root_uid="r0", node_id="n2", amount=90, b_root=120)[0] is False
        # A release makes a pending reservation available again.
        assert storage.reserve_node_budget(root_uid="r0", node_id="n3", amount=30, b_root=120)[0] is True
        assert storage.budget_totals()["samples_pending"] == 30
        storage.release_node_reservation("r0", "n3")
        assert storage.budget_totals() == {"samples_used": 90, "samples_pending": 0}
        # Idempotent commit: no duplicate pair rows on replay.
        storage.commit_node(
            root_uid="r0",
            node_id="n1",
            parent_node_id=None,
            depth=1,
            stop_reason="expanded",
            result={"node_id": "n1", "M": 2},
            pairs=[_pair("r0", "n1", 0), _pair("r0", "n1", 1)],
            actual_solver_samples=90,
        )
        assert storage.count_pairs_for_root("r0") == 2
        assert storage.budget_totals() == {"samples_used": 90, "samples_pending": 0}
        # Run-level cap across roots: 90 used; r1 requests 90 with cap 150 -> refused.
        ok, reason = storage.reserve_node_budget(
            root_uid="r1", node_id="n1", amount=90, b_root=120, max_total_samples=150
        )
        assert ok is False and reason.startswith("run_budget: total=90 + 90 > 150")
        ok, reason = storage.reserve_node_budget(
            root_uid="r1", node_id="n1", amount=60, b_root=120, max_total_samples=150
        )
        assert (ok, reason) == (True, "reserved")
        # Per-root actuals are independent even though run-level total includes both.
        assert storage.samples_used_for_root("r0") == 90
        assert storage.samples_used_for_root("r1") == 0
        assert storage.budget_totals() == {"samples_used": 90, "samples_pending": 60}
    finally:
        storage.close()


def test_stale_root_recovery_only_reclaims_dead_owners(tmp_path):
    storage = Storage(tmp_path / "db.sqlite3")
    try:
        storage.register_roots(_roots(2), shard_count=1)
        import os
        import socket

        host = socket.gethostname()
        stale = storage.claim_next_root(
            shard_index=0, worker_id=f"dead@pid999999@host{host}", lease_seconds=999
        )
        live = storage.claim_next_root(
            shard_index=0, worker_id=f"live@pid{os.getpid()}@host{host}", lease_seconds=999
        )
        assert stale is not None and live is not None
        # Reserve pending node work for the dead root; it must be preserved so
        # resume continues without re-spending.
        assert storage.reserve_node_budget(root_uid=stale["root_uid"], node_id="n1", amount=90, b_root=120)[0]
        stats = storage.recover_stale_work()
        assert stats["roots_released"] == 1
        assert storage.get_root(stale["root_uid"])["status"] == "queued"
        assert storage.get_root(live["root_uid"])["status"] == "running"
        assert storage.budget_totals()["samples_pending"] == 90
    finally:
        storage.close()


def test_cost_ledger_reservations_are_atomic_and_reconciled(tmp_path):
    storage = Storage(tmp_path / "db.sqlite3")
    try:
        ok, reason = storage.reserve_cost(
            reservation_id="a", tokens=1000, usd=1.0, token_cap=1500, usd_cap=2.0
        )
        assert (ok, reason) == (True, "reserved")
        assert storage.reserve_cost(
            reservation_id="b", tokens=600, usd=0.1, token_cap=1500, usd_cap=2.0
        )[0] is False
        assert storage.reserve_cost(
            reservation_id="c", tokens=100, usd=1.5, token_cap=1500, usd_cap=2.0
        )[0] is False
        # A different reservation within cap succeeds.
        assert storage.reserve_cost(
            reservation_id="d", tokens=400, usd=0.5, token_cap=1500, usd_cap=2.0
        )[0] is True
        # Reconcile actuals (possibly lower than reserved) frees the difference.
        storage.reconcile_cost(reservation_id="a", actual_tokens=700, actual_usd=0.6)
        storage.reconcile_cost(reservation_id="a", actual_tokens=700, actual_usd=0.6)  # no double count
        # Now 1100 tokens/1.1 usd are occupied; 400 more fits under 1500.
        assert storage.reserve_cost(
            reservation_id="e", tokens=400, usd=0.2, token_cap=1500, usd_cap=2.0
        )[0] is True
        storage.release_cost("d")
        storage.release_cost("d")
        conn = sqlite3.connect(tmp_path / "db.sqlite3")
        try:
            ledger = dict(conn.execute("SELECT kind, spent FROM run_ledger").fetchall())
            reserved = dict(conn.execute("SELECT kind, reserved FROM run_ledger").fetchall())
            statuses = dict(conn.execute("SELECT reservation_id, status FROM cost_reservations").fetchall())
        finally:
            conn.close()
        assert ledger == {"tokens": pytest.approx(700.0), "usd": pytest.approx(0.6)}
        assert reserved == {"tokens": pytest.approx(400.0), "usd": pytest.approx(0.2)}
        assert statuses == {"a": "settled", "d": "released", "e": "reserved"}
    finally:
        storage.close()


def test_llm_and_tool_cache_round_trip(tmp_path):
    storage = Storage(tmp_path / "db.sqlite3")
    try:
        assert storage.get_llm_cache("k") is None
        storage.put_llm_cache(
            cache_key="k",
            role="solver",
            model="m",
            prompt_version="v1",
            state_hash="s",
            sample_slot="solver",
            sample_idx=0,
            request_hash="k",
            text='{"answer":"x"}',
            prompt_tokens=10,
            completion_tokens=3,
            provider="mock",
        )
        # INSERT OR IGNORE: a second put does not overwrite the cached response.
        storage.put_llm_cache(
            cache_key="k",
            role="solver",
            model="m",
            prompt_version="v1",
            state_hash="s",
            sample_slot="solver",
            sample_idx=0,
            request_hash="k",
            text='{"answer":"DIFFERENT"}',
            prompt_tokens=10,
            completion_tokens=3,
            provider="mock",
        )
        assert storage.get_llm_cache("k") == {
            "text": '{"answer":"x"}',
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "provider": "mock",
            "model": "m",
        }
        assert storage.get_tool_cache("t") is None
        payload_hash = "ph"
        storage.put_tool_cache(
            cache_key="t",
            corpus_version="cv1",
            action="search",
            payload_hash=payload_hash,
            result={"ok": True, "results": []},
        )
        storage.put_tool_cache(
            cache_key="t",
            corpus_version="cv1",
            action="search",
            payload_hash=payload_hash,
            result={"ok": True, "results": [{"docid": "other"}]},
        )
        assert storage.get_tool_cache("t") == {"ok": True, "results": []}
    finally:
        storage.close()


# ----------------------------------------------------------- export / report
def test_export_manifest_pair_trace_tree_invariants(tmp_path):
    out = run_small(tmp_path, n_roots=5)
    report = out.report
    manifest = load_export_manifest(out.export_dir)
    assert manifest["counts"] == {"n_pairs": 24, "n_traces": 16, "n_trees": 4}
    assert manifest["split"]["train_count"] == 4
    assert manifest["split"]["eval_count"] == 1
    assert manifest["split"]["train_eval_intersection_size"] == 0
    # Versions recorded in the export.
    versions = manifest["versions"]
    assert versions["config_hash"]
    assert set(versions["models"]) >= {"orchestrator", "subagent", "solver", "screening", "judge"}
    assert set(versions["prompt_versions"]) >= {"orchestrator", "subagent", "solver", "judge"}
    assert versions["scorer_version"] == "llm-judge-v1"
    assert versions["tokenizer"] == "simple-regex-tokenizer-v1"
    # Shard file hashes and row counts match the manifest.
    import hashlib

    for dataset, entry in manifest["datasets"].items():
        assert entry["rows"] == sum(f["rows"] for f in entry["files"])
        for item in entry["files"]:
            path = out.export_dir / item["name"]
            assert path.exists()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]

    pairs = list(iter_shard_records(out.export_dir, "sft_pairs"))
    traces = list(iter_shard_records(out.export_dir, "sft_traces"))
    trees = list(iter_shard_records(out.export_dir, "trees"))
    assert len(pairs) == 24 and len(traces) == 16 and len(trees) == 4
    assert len({p["pair_id"] for p in pairs}) == 24
    assert len({t["trace_id"] for t in traces}) == 16
    assert len({t["root_uid"] for t in trees}) == 4
    assert all(p["split"] == "train" for p in pairs)
    # Train roots only: the eval root from data/ is not in the export.
    import json as _json

    roots_path = out.data_dir / "roots.jsonl"
    eval_ids = {
        row["root_uid"]
        for row in map(_json.loads, roots_path.read_text(encoding="utf-8").splitlines())
        if row["split"] == "eval"
    }
    assert eval_ids and not (eval_ids & {p["root_uid"] for p in pairs})
    assert not (eval_ids & {t["root_uid"] for t in trees})

    # Pair record structure: question/answer, state hashes, baseline/post, generation.
    for pair in pairs:
        assert pair["question"] and pair["answer"]
        assert pair["state_pre_hash"] != pair["state_post_hash"]
        assert set(pair["baseline"]) == {"n_pre", "p_pre", "var_pre"}
        assert set(pair["post"]) == {"n_post", "p_post", "var_post"}
        assert pair["passed"] is True
        assert pair["gates"]["accuracy_up"] and pair["gates"]["p_min_ok"] and pair["gates"]["ig_ok"]
        assert pair["gates"]["gate_mode"] == "strict"
        assert pair["tokens"]["total"] > 0
        assert pair["tokens"]["question"] + pair["tokens"]["answer"] == pair["tokens"]["total"]
        assert pair["tokens"]["tokenizer"] == "simple-regex-tokenizer-v1"
        assert pair["selection"]["selection_order"] in (0, 1)
        assert pair["delta_I"] >= 0.05
        assert pair["post"]["p_post"] >= 0.6
        assert pair["post"]["p_post"] > pair["baseline"]["p_pre"]
        assert "gold" not in json.dumps(pair).lower()
        assert pair["generation"]["question"]
        assert pair["generation"]["subagent_steps"]

    # Trace structure: full root->leaf paths, one per selected leaf.
    for trace in traces:
        assert trace["root_uid"] not in eval_ids
        assert trace["split"] == "train"
        assert len(trace["turns"]) == len(trace["pair_ids"])
        assert trace["depth_terminal"] == len(trace["turns"]) + 1
        assert trace["depth_terminal"] == 3  # D_max=3 leaves
        assert trace["turns"][0]["question"] == pairs[0]["question"] or trace["turns"][0]["question"]
        assert trace["communication_tokens"] > 0

    # Trees aggregate nodes and IDs, and every referenced ID exists in export.
    pair_ids = {p["pair_id"] for p in pairs}
    trace_ids = {t["trace_id"] for t in traces}
    for tree in trees:
        assert tree["n_pairs"] == len(tree["pair_ids"]) == len(tree["sft_pairs"]) == 6
        assert tree["n_traces"] == len(tree["sft_traces"]) == 4
        assert all(
            len(trace["turns"]) == 2
            for trace in traces
            if trace["root_uid"] == tree["root_uid"]
        )
        assert set(tree["pair_ids"]) <= pair_ids
        assert set(tree["sft_traces"]) <= trace_ids
        assert tree["stats"]["nodes_expanded"] == 3
        # Root: K*(N+1) = 90.  Two depth-2 children inherit baseline n_pre from
        # their parent candidate's n_post, so each costs K*N = 80 new samples.
        assert tree["stats"]["solver_samples_used"] == 90 + 2 * 80
        assert tree["stats"]["branches_pruned"] == 0
        assert tree["stats"]["nodes_total"] == 7

    # Content hash is stable across re-exports and shard layouts.
    h1 = export_content_hash(out.export_dir, "sft_pairs")
    ht1 = export_content_hash(out.export_dir, "sft_traces")
    sharded_dir = tmp_path / "reexport_sharded"
    export_run(out.db_path, sharded_dir, shard_count=3)
    manifest2 = load_export_manifest(sharded_dir)
    assert manifest2["shard_count"] == 3
    assert 1 <= len(manifest2["datasets"]["sft_pairs"]["files"]) <= 3
    assert manifest2["datasets"]["sft_pairs"]["rows"] == 24
    assert export_content_hash(sharded_dir, "sft_pairs") == h1
    assert export_content_hash(sharded_dir, "sft_traces") == ht1
    # Re-exporting into the same directory is atomic and yields the same counts.
    manifest3 = export_run(out.db_path, out.export_dir, shard_count=1)
    assert manifest3["counts"] == manifest["counts"]


def test_report_contract_and_markdown(tmp_path):
    out = run_small(tmp_path, n_roots=5)
    report = out.report
    manifest = load_export_manifest(out.export_dir)
    assert report["n_pairs"] == manifest["counts"]["n_pairs"] == 24
    assert report["n_traces"] == manifest["counts"]["n_traces"] == 16
    assert report["n_trees"] == manifest["counts"]["n_trees"] == 4
    assert report["target"]["met"] is True
    assert report["target"]["target_pairs"] == 1
    assert report["db_train_pairs"] == 24
    # Samples: root = K*(N+1) = 90; every non-root expanded node inherits its
    # baseline from the parent candidate's n_post and costs only K*N = 80.
    # 4 roots * 90 + 8 children * 80 = 1000 new solver samples, all live.
    assert report["samples"]["solver_samples_used"] == 1000
    assert report["samples"]["solver_samples_nodes_sum"] == 1000
    assert report["samples"]["solver_samples_pending"] == 0
    assert report["samples"]["screening_samples_used"] == 0
    assert report["nodes"]["expanded"] == 12
    assert report["nodes"]["baselined"] == 12
    assert report["nodes"]["total"] == 4 + 8 + 16
    assert report["nodes"]["stop_reason_counts"] == {"expanded": 12, "max_depth": 16}
    assert report["candidates"]["evaluated"] == 96
    assert report["candidates"]["passed_gates"] == 96
    assert report["candidates"]["selected"] == 24
    assert report["candidates"]["dedup_dropped"] == 0
    # Pass rate by depth, with depths keyed from root=1.
    by_depth = report["pass_rate_by_depth"]
    assert set(by_depth) == {"1", "2", "3"}
    assert by_depth["1"]["nodes"] == 4 and by_depth["1"]["nodes_expanded"] == 4
    assert by_depth["1"]["candidates_evaluated"] == 32
    assert by_depth["1"]["candidates_passed"] == 32
    assert by_depth["1"]["pass_rate"] == pytest.approx(1.0)
    assert by_depth["1"]["pairs"] == 8
    assert by_depth["2"]["nodes"] == 8 and by_depth["2"]["pairs"] == 16
    assert by_depth["3"]["nodes"] == 16
    assert by_depth["3"]["nodes_expanded"] == 0
    assert by_depth["3"]["candidates_evaluated"] == 0
    assert by_depth["3"]["pass_rate"] is None
    assert by_depth["3"]["stop_reasons"] == {"max_depth": 16}
    # Cost/communication separation and split invariants.
    # Child baselines are inherited from the parent candidate's n_post without
    # any solver/judge call: solver_samples_used == live solver calls == 1000,
    # and no cache lookup is needed for an inherited baseline.
    assert report["labeling_cost"]["solver_calls"] == 1000
    assert report["samples"]["solver_samples_used"] == 1000
    assert report["cache"]["node_cache_hits"] == 0
    # Live calls: 1000 solver + 96 orchestrator + 96 subagent, plus 8 judge
    # verdicts (2 distinct answers per root: gold and INCORRECT).
    assert report["cache"]["node_live_calls"] == 1000 + 96 + 96 + 8
    # llm_cache entries: 1000 solver + 96 orchestrator + 96 subagent, plus
    # 8 judge responses (2 distinct answers per root).
    assert report["cache"]["llm_cache_entries"] == 1000 + 96 + 96 + 8
    assert report["communication_overhead"]["orchestrator_calls"] == 96
    assert report["communication_overhead"]["subagent_calls"] == 96
    assert report["communication_overhead"]["generated_candidate_question_answer_tokens"] == 96 * 22
    assert report["communication_overhead"]["selected_question_answer_tokens"] == 24 * 22
    assert report["split"]["train_eval_intersection_size"] == 0
    assert report["split"]["train_eval_intersection_empty"] is True
    assert report["split"]["non_train_roots_in_labeling_db"] == 0
    assert report["split"]["non_train_pairs_in_db"] == 0
    assert report["target"]["status"] == "TARGET_MET"
    assert report["roots"]["registered"] == 4
    assert report["roots"]["done"] == 4
    assert report["dead_letters"] == 0
    assert report["versions"]["seed"] == 42
    assert report["run"]["gate_mode"] == "strict"
    assert report["run"]["K"] == 10 and report["run"]["N"] == 8
    assert report["yield_per_root"] == pytest.approx(24 / 4)
    assert report["cost_per_pair_usd"] == pytest.approx(0.0)
    assert report["cache"]["llm_cache_entries"] > 0
    assert report["runtime"]["elapsed_seconds"] is not None
    for key in ("n_pairs", "n_traces", "cost_per_pair_usd", "yield_per_root", "pass_rate_by_depth"):
        assert key in report["definitions"]
    # Report markdown contains the required KPI fields.
    md = (out.run_dir / "report.md").read_text(encoding="utf-8")
    assert "24" in md and "16" in md
    assert "Pass rate by depth" in md
    assert "Cost per pair" in md and "Yield per attempted root" in md
    assert "n_traces" in md and "n_pairs" in md
    # Rebuilding the report without changing the DB is deterministic on content.
    rebuilt = build_report(out.db_path, export_manifest=manifest)
    assert rebuilt["n_pairs"] == report["n_pairs"]
    assert rebuilt["pass_rate_by_depth"] == report["pass_rate_by_depth"]
    assert "Labeling report" in render_report_markdown(rebuilt)


def test_node_records_contain_required_fields_and_stats(tmp_path):
    out = run_small(tmp_path, n_roots=5)
    conn = sqlite3.connect(f"file:{out.db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT * FROM nodes ORDER BY root_uid, depth").fetchall()
    finally:
        conn.close()
    assert len(rows) == 28  # 4 roots * 7 nodes
    for row in rows:
        assert row["status"] == "complete"
        result = json.loads(row["result_json"])
        assert row["stop_reason"] == result["stop_reason"]
        for field in (
            "node_id",
            "root_uid",
            "parent_node_id",
            "depth",
            "state_hash_pre",
            "state_pre",
            "baseline",
            "candidates",
            "selected",
            "M",
            "stop_reason",
            "children",
            "sft_pairs",
            "stats",
        ):
            assert field in result, field
        stats = result["stats"]
        # Documented naming: node-level solver_samples_used; nodes_expanded is
        # aggregated at tree/report level.
        assert isinstance(stats["solver_samples_used"], int)
        assert isinstance(stats["branches_pruned"], int)
        # Literal spec fields are present on every node checkpoint.
        assert stats["samples_used"] == stats["solver_samples_used"] + stats["screening_samples_used"]
        assert stats["nodes_expanded"] in (0, 1)
        assert result["M"] == len(result["sft_pairs"])
        if result["stop_reason"] == "expanded":
            assert stats["samples_charged"] == stats["solver_samples_used"] + stats["screening_samples_used"]
            baseline = result["baseline"]
            assert set(baseline) == {"n_pre", "p_pre", "var_pre"}
            assert len(result["candidates"]) == 8
            assert len(result["selected"]) == 2
            assert len(result["children"]) == 2
            depth = int(row["depth"])
            expected_pre = 5 if depth == 1 else 7
            expected_post = 7 if depth == 1 else 8
            assert baseline["n_pre"] == expected_pre
            assert stats["solver_samples_used"] == (90 if depth == 1 else 80)
            assert stats["baseline_inherited"] is (depth > 1)
            assert stats["baseline_source"] == (
                "sampled_root" if depth == 1 else "inherited_parent_post"
            )
            p_pre = (expected_pre + 0.5) / 11.0
            p_post = (expected_post + 0.5) / 11.0
            assert baseline["p_pre"] == pytest.approx(p_pre)
            assert baseline["var_pre"] == pytest.approx(p_pre * (1 - p_pre))
            for cand in result["candidates"]:
                for field in (
                    "i",
                    "question",
                    "answer",
                    "n_post",
                    "p_post",
                    "var_post",
                    "delta_I",
                    "tokens",
                    "passed",
                ):
                    assert field in cand, field
                assert cand["n_post"] == expected_post
                assert cand["p_post"] == pytest.approx(p_post)
                assert cand["var_post"] == pytest.approx(p_post * (1 - p_post))
                assert cand["delta_I"] > 0.05
                assert cand["tokens"] == cand["tokens_question"] + cand["tokens_answer"]
                assert cand["passed"] is True
            assert result["selected"] == [0, 1]
        else:
            assert result["stop_reason"] == "max_depth"
            assert result["baseline"] is None
            assert result["stats"]["solver_samples_used"] == 0
            assert result["M"] == 0
