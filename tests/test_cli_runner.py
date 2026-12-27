"""CLI end-to-end commands and runner manifest/split/resume invariants."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys

import pytest
import yaml

from mas_labeling import cli
from mas_labeling import runner as runner_mod
from mas_labeling.config import LabelingConfig, config_hash, config_to_dict, load_config
from mas_labeling.data import generate_mock_dataset, load_prepared_dataset
from mas_labeling.export import export_content_hash, load_export_manifest
from mas_labeling.runner import (
    ProjectionGateError,
    RunManifestMismatch,
    export_and_report,
    run_pipeline,
)
from mas_labeling.utils import iter_jsonl

from support import ROOT, SPLIT_SALT, make_config, make_mock_dataset, run_small


def _write_config(path, config: LabelingConfig):
    path.write_text(yaml.safe_dump(config_to_dict(config), sort_keys=False), encoding="utf-8")
    return path


def _db_counts(db_path) -> dict:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return {
            "calls": conn.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0],
            "pairs": conn.execute("SELECT COUNT(*) FROM pairs").fetchone()[0],
            "nodes": conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0],
            "roots_done": conn.execute("SELECT COUNT(*) FROM roots WHERE status='done'").fetchone()[0],
            "roots_queued": conn.execute("SELECT COUNT(*) FROM roots WHERE status='queued'").fetchone()[0],
        }
    finally:
        conn.close()


# ------------------------------------------------------------------- CLI


def test_cli_full_pipeline_smoke(tmp_path, capsys):
    data_dir = tmp_path / "data"
    run_dir = tmp_path / "run"
    sft_dir = tmp_path / "sft"
    cfg_path = tmp_path / "config.yaml"

    # prepare-mock
    assert (
        cli.main(
            [
                "prepare-mock",
                "--out",
                str(data_dir),
                "--roots",
                "5",
                "--salt",
                SPLIT_SALT,
                "--json",
            ]
        )
        == 0
    )
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["roots_total"] == 5
    assert prepared["train_count"] == 4 and prepared["eval_count"] == 1
    assert (data_dir / "corpus.sqlite3").exists()
    assert (data_dir / "eval_evidence.jsonl").exists()
    assert prepared["eval_fraction"] == 0.2

    config = make_config(
        5,
        run={
            "name": "cli-run",
            "require_projection_pass": True,
            "workers": 1,
            "max_solver_samples": 5000,
            "max_labeling_usd": 5.0,
            "max_labeling_tokens": 2_000_000,
        },
        sampling={"D_max": 3, "M_max": 2},
        target_pairs=24,
        data={"eval_fraction": 0.2, "split_salt": SPLIT_SALT},
        tools={"kind": "none"},
        llm={"requests_per_minute": 100_000},
    )
    _write_config(cfg_path, config)

    # project (uses frozen dataset counts)
    assert cli.main(["project", "--config", str(cfg_path), "--data-dir", str(data_dir), "--json"]) == 0
    proj = json.loads(capsys.readouterr().out)
    assert proj["projection"]["verdict"] == "PASS_ANALYTIC"
    assert proj["projection"]["totals"]["n_pairs"] == 24
    assert proj["projection"]["totals"]["n_traces"] == 16
    assert proj["projection"]["totals"]["solver_samples"] == 1080
    assert proj["projection"]["roots_total"] == 5
    assert proj["projection"]["roots_train"] == 4 and proj["projection"]["roots_eval"] == 1

    # run
    assert cli.main(["run", "--config", str(cfg_path), "--data-dir", str(data_dir), "--run-dir", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "n_pairs=24 n_traces=16" in out
    assert "export counts:" in out
    report = json.loads((run_dir / "report.json").read_text())
    assert report["n_pairs"] == 24 and report["n_traces"] == 16
    assert report["target"]["met"] is True and report["target"]["status"] == "TARGET_MET"
    assert report["split"]["train_eval_intersection_size"] == 0
    assert report["roots"]["done"] == 4 and report["roots"]["queued"] == 0
    assert (run_dir / "report.md").exists()
    manifest = load_export_manifest(run_dir / "export")
    assert manifest["counts"] == {"n_pairs": 24, "n_traces": 16, "n_trees": 4}

    # status
    assert cli.main(["status", "--run-dir", str(run_dir)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["pairs"] == 24
    assert status["nodes"] == 28
    assert status["root_status"] == {"done": 4}
    assert status["node_stop_reasons"] == {"expanded": 12, "max_depth": 16}
    assert status["dead_letters"] == 0
    assert status["projection_verdict"] == "PASS_ANALYTIC"
    assert status["run_stop_reason"] is None
    assert status["config_hash"] == config_hash(config)

    # sft (build + validate)
    assert (
        cli.main(
            [
                "sft",
                "--run-dir",
                str(run_dir),
                "--out-dir",
                str(sft_dir),
                "--shards",
                "2",
                "--validate",
                "--json",
            ]
        )
        == 0
    )
    sft_manifest = json.loads(capsys.readouterr().out)
    assert sft_manifest["counts"]["n_pairs"] == 24
    assert sft_manifest["counts"]["n_examples"] == 48
    assert sft_manifest["counts"]["by_role"] == {"orchestrator": 24, "subagent": 24}
    assert sft_manifest["validation"]["valid"] is True
    assert cli.main(["sft", "--validate-only", "--out-dir", str(sft_dir), "--json"]) == 0
    validation = json.loads(capsys.readouterr().out)
    assert validation["valid"] is True and validation["n_examples"] == 48

    # export (re-export + report only) keeps content hashes.
    hash_before = export_content_hash(run_dir / "export", "sft_pairs")
    assert cli.main(["export", "--config", str(cfg_path), "--run-dir", str(run_dir), "--json"]) == 0
    exported = json.loads(capsys.readouterr().out)
    assert exported["export_manifest"]["counts"]["n_pairs"] == 24
    assert export_content_hash(run_dir / "export", "sft_pairs") == hash_before
    assert json.loads((run_dir / "report.json").read_text())["n_pairs"] == 24

    # `run --report-only` rebuilds export + report without touching the DB.
    counts_before = _db_counts(run_dir / "labeling.sqlite3")
    assert cli.main(["run", "--config", str(cfg_path), "--run-dir", str(run_dir), "--report-only"]) == 0
    assert _db_counts(run_dir / "labeling.sqlite3") == counts_before
    capsys.readouterr()


def test_cli_build_corpus_jsonl_and_prepare_browsecomp_local(tmp_path, capsys):
    jsonl = tmp_path / "docs.jsonl"
    docs = [
        {"docid": "a", "url": "u1", "text": "alpha beta gamma"},
        {"docid": "b", "url": "u2", "text": "delta epsilon"},
    ]
    jsonl.write_text("".join(json.dumps(d) + "\n" for d in docs))
    db_path = tmp_path / "corpus.sqlite3"
    assert cli.main(["build-corpus", "--out", str(db_path), "--jsonl", str(jsonl), "--json"]) == 0
    built = json.loads(capsys.readouterr().out)
    assert built["documents"] == 2
    assert built["corpus_version"] and built["manifest_path"].endswith(".manifest.json")
    assert db_path.exists()

    questions = tmp_path / "questions.jsonl"
    questions.write_text(
        "".join(
            json.dumps({"query_id": f"q{i}", "query": f"Question {i}?", "answer": f"A{i}"}) + "\n"
            for i in range(10)
        )
    )
    out = tmp_path / "bc"
    assert (
        cli.main(
            [
                "prepare-browsecomp",
                "--out",
                str(out),
                "--questions-jsonl",
                str(questions),
                "--salt",
                "cli-salt",
                "--json",
            ]
        )
        == 0
    )
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["roots_total"] == 10
    assert prepared["train_count"] == 8 and prepared["eval_count"] == 2
    assert prepared["source"]["revision"] == "144cff8e35b5eaef7e526346aa60774a9deb941f"
    assert (out / "split_manifest.json").exists()


def test_cli_eval_with_subset_config(tmp_path, capsys):
    data_dir = tmp_path / "data"
    generate_mock_dataset(data_dir, n_roots=5, salt="cli-eval", eval_fraction=0.2)
    eval_cfg = {
        "run": {
            "name": "cli-eval",
            "seed": 42,
            "workers": 2,
            "max_rounds": 2,
            "max_tool_rounds": 4,
            "requests_per_minute": 100000,
            "max_concurrency": 8,
        },
        "data_dir": str(data_dir),
        "out_dir": str(tmp_path / "eval_out"),
        "tools": {"kind": "none"},
        "models": {"default": {"provider": "mock", "model": "mock-70b"}},
        "methods": [
            {
                "name": "joint_sft_ig",
                "kind": "mas",
                "prompt_style": "sft_ig",
                "mock_profile": "joint_sft_ig",
            }
        ],
        "conditions": [
            {"name": "full", "kind": "full", "evidence_available": True},
            {"name": "empty", "kind": "empty", "evidence_available": False},
        ],
    }
    cfg_path = tmp_path / "eval.yaml"
    cfg_path.write_text(yaml.safe_dump(eval_cfg))
    assert cli.main(["eval", "--config", str(cfg_path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_configs"] == 2
    assert out["counts"] == {"cells": 2, "episodes": 2, "eval_roots": 1}
    report = json.loads((tmp_path / "eval_out" / "eval_report.json").read_text())
    assert report["cells"]["joint_sft_ig__full"]["correct_rate"] == 1.0
    assert report["cells"]["joint_sft_ig__empty"]["overtrust_rate"] == 1.0


def test_module_entrypoint_help_and_project_shipped_configs():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    help_run = subprocess.run(
        [sys.executable, "-m", "mas_labeling", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert help_run.returncode == 0
    for command in ("prepare-mock", "prepare-browsecomp", "build-corpus", "project", "run", "sft", "eval", "status"):
        assert command in help_run.stdout
    proj = subprocess.run(
        [
            sys.executable,
            "-m",
            "mas_labeling",
            "project",
            "--config",
            "configs/browsecomp_strict_D5_reference.yaml",
            "--json",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proj.returncode == 0, proj.stderr
    parsed = json.loads(proj.stdout)["projection"]
    assert parsed["verdict"] == "INSUFFICIENT"
    assert parsed["totals"]["n_pairs"] == pytest.approx(8092.5)


# ------------------------------------------------------------------ runner


def test_runner_dataset_config_mismatch_and_manifest_immutability(tmp_path):
    data_dir = make_mock_dataset(tmp_path / "data", n_roots=5)
    config = make_config(5, sampling={"D_max": 3, "M_max": 2}, target_pairs=1)
    run_dir = tmp_path / "run"
    first = run_pipeline(config, data_dir=data_dir, run_dir=run_dir)
    assert first["report"]["n_pairs"] == 24
    manifest0 = first["manifest"]

    # run.roots_total must match frozen dataset.
    with pytest.raises(ValueError, match="roots_total"):
        run_pipeline(make_config(6, sampling={"D_max": 3, "M_max": 2}), data_dir=data_dir, run_dir=tmp_path / "x1")
    # eval_fraction must match frozen split.
    with pytest.raises(ValueError, match="eval_fraction"):
        run_pipeline(
            make_config(5, data={"eval_fraction": 0.25}, sampling={"D_max": 3, "M_max": 2}),
            data_dir=data_dir,
            run_dir=tmp_path / "x2",
        )
    # Different config in the same run dir is refused (config hash mismatch).
    with pytest.raises(RunManifestMismatch, match="config_hash"):
        run_pipeline(
            make_config(5, sampling={"D_max": 3, "M_max": 2}, target_pairs=2),
            data_dir=data_dir,
            run_dir=run_dir,
        )
    # Different seed is refused too.
    with pytest.raises(RunManifestMismatch, match="config_hash"):
        run_pipeline(
            make_config(5, sampling={"D_max": 3, "M_max": 2}, run={"seed": 43}, target_pairs=1),
            data_dir=data_dir,
            run_dir=run_dir,
        )
    # Different mock options are refused.
    with pytest.raises(RunManifestMismatch, match="mock_options"):
        run_pipeline(
            config,
            data_dir=data_dir,
            run_dir=run_dir,
            mock_options={"identical_candidates": True},
        )
    # Fresh run resets the DB and accepts the new config.
    fresh = run_pipeline(
        make_config(5, sampling={"D_max": 2, "M_max": 2}, target_pairs=1),
        data_dir=data_dir,
        run_dir=run_dir,
        fresh=True,
    )
    assert fresh["report"]["n_pairs"] == 8
    assert fresh["manifest"]["config_hash"] != manifest0["config_hash"]

    # A different frozen split with the same shape is refused on resume.
    other_data = tmp_path / "other_data"
    generate_mock_dataset(other_data, n_roots=5, salt="different-salt", eval_fraction=0.2)
    with pytest.raises(RunManifestMismatch, match="split"):
        run_pipeline(
            make_config(5, sampling={"D_max": 2, "M_max": 2}, target_pairs=1),
            data_dir=other_data,
            run_dir=run_dir,
        )


def test_runner_resume_replays_zero_live_calls_and_same_export(tmp_path, monkeypatch):
    data_dir = make_mock_dataset(tmp_path / "data", n_roots=5)
    config = make_config(5, sampling={"D_max": 3, "M_max": 2}, target_pairs=1, run={"workers": 1})
    run_dir = tmp_path / "run"
    mock_opts = {"record_calls": True}
    original_build = runner_mod.build_mock_llm

    created = []

    def spy_build(roots, golds, mock_options=None):
        mock = original_build(roots, golds, mock_options=mock_options)
        created.append(mock)
        return mock

    monkeypatch.setattr(runner_mod, "build_mock_llm", spy_build)
    first = run_pipeline(config, data_dir=data_dir, run_dir=run_dir, mock_options=mock_opts)
    assert len(created) == 1 and created[0].total_calls > 0
    counts0 = _db_counts(run_dir / "labeling.sqlite3")
    assert counts0["roots_done"] == 4 and counts0["roots_queued"] == 0
    pair_hash0 = export_content_hash(run_dir / "export", "sft_pairs")
    trace_hash0 = export_content_hash(run_dir / "export", "sft_traces")
    report0 = json.loads((run_dir / "report.json").read_text())

    second = run_pipeline(config, data_dir=data_dir, run_dir=run_dir, mock_options=mock_opts)
    assert len(created) == 2
    assert created[1].total_calls == 0  # all roots already complete: zero live calls
    assert _db_counts(run_dir / "labeling.sqlite3") == counts0
    assert second["report"]["n_pairs"] == first["report"]["n_pairs"] == 24
    assert second["report"]["n_traces"] == first["report"]["n_traces"] == 16
    assert second["report"]["samples"]["solver_samples_used"] == report0["samples"]["solver_samples_used"]
    assert export_content_hash(run_dir / "export", "sft_pairs") == pair_hash0
    assert export_content_hash(run_dir / "export", "sft_traces") == trace_hash0


def test_runner_projection_gate_blocks_and_override_records_event(tmp_path):
    data_dir = make_mock_dataset(tmp_path / "data", n_roots=5)
    gated = make_config(
        5,
        sampling={"D_max": 3, "M_max": 2},
        run={"require_projection_pass": True},
        target_pairs=10_000,
    )
    run_dir = tmp_path / "gated"
    with pytest.raises(ProjectionGateError) as info:
        run_pipeline(gated, data_dir=data_dir, run_dir=run_dir)
    assert info.value.projection["verdict"] == "INSUFFICIENT"
    assert info.value.projection["target"]["met"] is False
    assert "yield projection gate failed" in str(info.value)
    assert not run_dir.exists()

    override = make_config(
        5,
        sampling={"D_max": 3, "M_max": 2},
        run={"require_projection_pass": False},
        target_pairs=10_000,
    )
    result = run_pipeline(override, data_dir=data_dir, run_dir=tmp_path / "override")
    assert result["projection"]["verdict"] == "INSUFFICIENT"
    report = result["report"]
    assert report["target"]["met"] is False and report["target"]["status"] == "TARGET_NOT_MET"
    assert report["n_pairs"] == 24
    conn = sqlite3.connect(f"file:{tmp_path / 'override' / 'labeling.sqlite3'}?mode=ro", uri=True)
    try:
        events = [r[0] for r in conn.execute("SELECT kind FROM events").fetchall()]
    finally:
        conn.close()
    assert "projection_gate_overridden" in events


def test_runner_max_roots_shards_and_export_only(tmp_path):
    data_dir = tmp_path / "data"
    generate_mock_dataset(data_dir, n_roots=11, salt=SPLIT_SALT, eval_fraction=0.2)
    roots, _, split = load_prepared_dataset(data_dir)
    assert split["train_count"] == 9 and split["eval_count"] == 2
    config = make_config(
        11,
        sampling={"D_max": 2, "M_max": 2},
        run={"shard_count": 2, "workers": 1},
        target_pairs=1,
    )
    run_dir = tmp_path / "run"
    # Only shard 0 first.
    part = run_pipeline(config, data_dir=data_dir, run_dir=run_dir, shards=[0])
    conn = sqlite3.connect(f"file:{run_dir / 'labeling.sqlite3'}?mode=ro", uri=True)
    try:
        by_shard = dict(
            conn.execute("SELECT shard, COUNT(*) FROM roots GROUP BY shard").fetchall()
        )
    finally:
        conn.close()
    assert sum(by_shard.values()) == 9 and set(by_shard) == {0, 1}
    assert part["report"]["roots"]["done"] == by_shard[0]
    assert part["report"]["roots"]["queued"] == by_shard[1]
    assert part["report"]["n_pairs"] == 2 * by_shard[0]
    # Eval roots never enter the labeling DB.
    assert _db_counts(run_dir / "labeling.sqlite3")["roots_done"] + _db_counts(run_dir / "labeling.sqlite3")["roots_queued"] == 9

    # Now shard 1, then resume everything: total pairs = 9 roots * 2.
    mid = run_pipeline(config, data_dir=data_dir, run_dir=run_dir, shards=[1])
    assert mid["report"]["roots"]["done"] == 9
    assert mid["report"]["n_pairs"] == 18
    assert mid["report"]["roots"]["queued"] == 0

    # Fresh small run with max_roots=2 that stops early, then resumes without cap.
    data_dir2 = make_mock_dataset(tmp_path / "data2", n_roots=11)
    config2 = make_config(11, sampling={"D_max": 2, "M_max": 2}, run={"workers": 1}, target_pairs=1)
    run_dir2 = tmp_path / "run2"
    limited = run_pipeline(
        config2, data_dir=data_dir2, run_dir=run_dir2, max_roots=2, do_export=False, do_report=False
    )
    assert limited["summary"]["roots_claimed"] == 2
    assert limited["summary"]["roots_done"] == 2
    assert "export_manifest" not in limited and "report" not in limited
    assert not (run_dir2 / "export").exists()
    counts = _db_counts(run_dir2 / "labeling.sqlite3")
    assert counts["roots_done"] == 2 and counts["roots_queued"] == 7
    calls_after_two = counts["calls"]

    # export_and_report builds export/report from the existing DB without new calls.
    rebuilt = export_and_report(config2, run_dir=run_dir2)
    assert rebuilt["report"]["n_pairs"] == 4
    assert rebuilt["report"]["roots"]["done"] == 2
    assert rebuilt["report"]["roots"]["queued"] == 7
    assert _db_counts(run_dir2 / "labeling.sqlite3")["calls"] == calls_after_two

    # Resume to completion: remaining 7 roots only, no repeated calls for the 2 done roots.
    full = run_pipeline(config2, data_dir=data_dir2, run_dir=run_dir2)
    assert full["summary"]["roots_claimed"] == 7
    assert full["summary"]["roots_done"] == 7
    assert full["report"]["roots"]["done"] == 9
    assert full["report"]["n_pairs"] == 18
    assert full["report"]["roots"]["queued"] == 0


def test_runner_resume_runtime_changes_logged_science_or_shard_rejected(tmp_path):
    from mas_labeling.config import runtime_hash, science_hash

    data_dir = make_mock_dataset(tmp_path / "data", n_roots=5)
    base = make_config(
        5, sampling={"D_max": 3, "M_max": 2}, run={"workers": 1}, target_pairs=1
    )
    run_dir = tmp_path / "run"
    first = run_pipeline(base, data_dir=data_dir, run_dir=run_dir)
    assert first["report"]["n_pairs"] == 24
    manifest0 = first["manifest"]
    assert manifest0["schema_version"] == 2
    assert manifest0["science_hash"] == science_hash(base)
    assert manifest0["science_hash"] == config_hash(base)
    assert manifest0["runtime_hash"] == runtime_hash(base)
    assert manifest0["shard_count"] == 1
    assert manifest0["science_config"]["sampling"]["K"] == 10
    assert manifest0["runtime_config"]["run"]["workers"] == 1
    # Manifest records effective decoding: roles fall back to sampling.tau
    # and the judge stays at its deterministic 64-token / temp-0 defaults.
    versions = manifest0["model_versions"]
    assert versions["solver"]["temperature"] == pytest.approx(0.7)
    assert versions["judge"]["temperature"] == 0.0
    assert versions["judge"]["max_tokens"] == 64
    pair_hash0 = export_content_hash(run_dir / "export", "sft_pairs")

    # Operational/deployment changes are allowed on resume and audited.
    raw = config_to_dict(base)
    raw["run"].update(
        {"workers": 4, "claim_lease_seconds": 90, "max_labeling_usd": 100.0}
    )
    raw["llm"].update({"max_concurrency": 8, "requests_per_minute": 500})
    raw["models"]["default"]["timeout"] = 45.0
    raw["storage"] = {"busy_timeout": 45.0}
    runtime_changed = LabelingConfig.model_validate(raw)
    assert science_hash(runtime_changed) == science_hash(base)
    assert runtime_hash(runtime_changed) != runtime_hash(base)

    calls_before = _db_counts(run_dir / "labeling.sqlite3")["calls"]
    resumed = run_pipeline(runtime_changed, data_dir=data_dir, run_dir=run_dir)
    assert resumed["report"]["n_pairs"] == first["report"]["n_pairs"] == 24
    assert _db_counts(run_dir / "labeling.sqlite3")["calls"] == calls_before
    assert resumed["manifest"]["science_hash"] == manifest0["science_hash"]
    assert resumed["manifest"]["runtime_hash"] == runtime_hash(runtime_changed)
    assert resumed["manifest"]["runtime_config"]["run"]["workers"] == 4
    assert resumed["manifest"]["science_config"]["sampling"]["K"] == 10
    assert export_content_hash(run_dir / "export", "sft_pairs") == pair_hash0

    conn = sqlite3.connect(f"file:{run_dir / 'labeling.sqlite3'}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT payload_json FROM events WHERE kind='runtime_config_changed' ORDER BY rowid"
        ).fetchall()
        stored_manifest = json.loads(
            conn.execute("SELECT value FROM meta WHERE key='run_manifest'").fetchone()["value"]
        )
    finally:
        conn.close()
    events = [json.loads(row["payload_json"]) for row in rows]
    assert len(events) == 1
    changed = set(events[0]["changed"])
    assert {
        "run.workers",
        "run.claim_lease_seconds",
        "run.max_labeling_usd",
        "llm.max_concurrency",
        "llm.requests_per_minute",
        "models.default.timeout",
        "storage.busy_timeout",
    } <= changed
    assert events[0]["old_runtime_hash"] == manifest0["runtime_hash"]
    assert events[0]["new_runtime_hash"] == runtime_hash(runtime_changed)
    assert stored_manifest["runtime_hash"] == runtime_hash(runtime_changed)

    # Resuming again with unchanged runtime config logs no new event.
    run_pipeline(runtime_changed, data_dir=data_dir, run_dir=run_dir)
    conn = sqlite3.connect(f"file:{run_dir / 'labeling.sqlite3'}?mode=ro", uri=True)
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM events WHERE kind='runtime_config_changed'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert count == 1

    # Scientific changes are still refused, including tool semantics.
    science_raw = config_to_dict(runtime_changed)
    science_raw["sampling"]["K"] = 9
    with pytest.raises(RunManifestMismatch, match="config_hash"):
        run_pipeline(
            LabelingConfig.model_validate(science_raw),
            data_dir=data_dir,
            run_dir=run_dir,
        )
    tool_raw = config_to_dict(runtime_changed)
    tool_raw["tools"]["top_k"] = 6
    with pytest.raises(RunManifestMismatch, match="config_hash"):
        run_pipeline(
            LabelingConfig.model_validate(tool_raw),
            data_dir=data_dir,
            run_dir=run_dir,
        )
    # Judge decoding identity is science too.
    judge_raw = config_to_dict(runtime_changed)
    judge_raw["models"]["judge"] = {"max_tokens": 128}
    with pytest.raises(RunManifestMismatch, match="config_hash"):
        run_pipeline(
            LabelingConfig.model_validate(judge_raw),
            data_dir=data_dir,
            run_dir=run_dir,
        )

    # run.shard_count is runtime-hash neutral but must stay frozen on resume.
    shard_raw = config_to_dict(runtime_changed)
    shard_raw["run"]["shard_count"] = 2
    shard_cfg = LabelingConfig.model_validate(shard_raw)
    assert science_hash(shard_cfg) == science_hash(runtime_changed)
    assert runtime_hash(shard_cfg) != runtime_hash(runtime_changed)
    with pytest.raises(RunManifestMismatch, match="shard_count"):
        run_pipeline(shard_cfg, data_dir=data_dir, run_dir=run_dir)

    # Legacy schema-v1 manifests are not compatible with the new science hash.
    conn = sqlite3.connect(str(run_dir / "labeling.sqlite3"))
    try:
        legacy = dict(stored_manifest)
        legacy.pop("schema_version", None)
        legacy.pop("science_hash", None)
        legacy["config_hash"] = "legacy-hash"
        conn.execute(
            "UPDATE meta SET value=? WHERE key='run_manifest'",
            (json.dumps(legacy, ensure_ascii=False, sort_keys=True),),
        )
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(RunManifestMismatch, match="config_hash"):
        run_pipeline(runtime_changed, data_dir=data_dir, run_dir=run_dir)
