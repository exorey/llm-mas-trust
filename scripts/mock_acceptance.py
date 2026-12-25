#!/usr/bin/env python3
"""End-to-end mock acceptance suite for the strict labeling + SFT + eval pipeline.

Steps (all deterministic, no network / GPU / API key):
  1. smoke      5-root mock dataset, D=3 / M=2 strict labeling (CLI-equivalent).
  2. load       321-root mock dataset (257 train / 64 eval), D=4 / M=3, B=1200
                -> expected 10,023 verified pairs >= 10,000, 6,939 traces.
  3. export checks: unique pair/trace IDs, train-only roots, projection match,
                deterministic content hash on re-export.
  4. sft        streaming orchestrator + subagent role examples from all pairs,
                validated; no gold-answer leakage for each example's own root.
  5. eval       full 35-cell x 64-eval-root matrix run twice -> identical
                eval_episodes_content_hash, 0 errors, method signatures distinct.
  6. resume     kill (CancelledError mid-node) -> resume vs clean run:
                identical export content hash, zero repeated live model calls.
  7. projections for all shipped configs (analytic gate + escalation row).

Writes reports/acceptance/acceptance_summary.json and acceptance_report.md.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import platform
import resource
import shutil
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from mas_labeling import cli as cli_mod  # noqa: E402
from mas_labeling.config import LabelingConfig, load_config  # noqa: E402
from mas_labeling.corpus import SQLiteCorpus  # noqa: E402
from mas_labeling.data import generate_mock_dataset, load_prepared_dataset  # noqa: E402
from mas_labeling.eval import load_eval_config, run_eval  # noqa: E402
from mas_labeling.eval.conditions import write_mock_eval_evidence_mapping  # noqa: E402
from mas_labeling.eval.report import eval_episodes_content_hash  # noqa: E402
from mas_labeling.export import (  # noqa: E402
    export_content_hash,
    export_run,
    iter_shard_records,
    load_export_manifest,
)
from mas_labeling.projection import projection_from_config  # noqa: E402
from mas_labeling.runner import run_pipeline  # noqa: E402
from mas_labeling.sft import (  # noqa: E402
    build_sft_role_examples,
    iter_sft_examples,
    load_sft_manifest,
    sft_content_hash,
    validate_sft_dataset,
)
from mas_labeling.utils import iter_jsonl  # noqa: E402

DOMAIN = "acceptance"


def peak_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def prepare_mock(data_dir: Path, roots: int) -> dict[str, Any]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli_mod.main(["prepare-mock", "--out", str(data_dir), "--roots", str(roots)])
    if code != 0:
        raise RuntimeError(f"prepare-mock failed with {code}")
    return json.loads(buf.getvalue())


def sqlite_scalar(db: Path, query: str) -> Any:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        row = conn.execute(query).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def run_step(name: str, fn):
    started = time.perf_counter()
    print(f"[acceptance] {name} ...", flush=True)
    value = fn()
    elapsed = time.perf_counter() - started
    print(f"[acceptance] {name}: {elapsed:.2f}s", flush=True)
    return value, elapsed


# --------------------------------------------------------------------- steps
def step_smoke(work: Path) -> dict[str, Any]:
    data_dir = ROOT / "data" / "mock_smoke"
    prep = prepare_mock(data_dir, 5)
    config = load_config(ROOT / "configs" / "mock_smoke.yaml")
    run_dir = work / "smoke"
    result = run_pipeline(config, data_dir=data_dir, run_dir=run_dir, fresh=True)
    report = result["report"]
    assert report["n_pairs"] == 24, report["n_pairs"]
    assert report["n_traces"] == 16, report["n_traces"]
    assert report["n_trees"] == 4, report["n_trees"]
    return {
        "data": prep,
        "run_dir": str(run_dir),
        "n_pairs": report["n_pairs"],
        "n_traces": report["n_traces"],
        "n_trees": report["n_trees"],
        "solver_samples": report["samples"]["solver_samples_used"],
        "report": {
            "n_pairs": report["n_pairs"],
            "n_traces": report["n_traces"],
            "yield_per_root": report["yield_per_root"],
            "pass_rate_by_depth": report["pass_rate_by_depth"],
        },
    }


def step_load(work: Path, roots: int = 321) -> dict[str, Any]:
    data_dir = ROOT / "data" / "mock_load"
    prep = prepare_mock(data_dir, roots)
    config = load_config(ROOT / "configs" / "mock_load.yaml")
    run_dir = work / "load"
    rss_before = peak_rss_mib()
    started = time.perf_counter()
    result = run_pipeline(config, data_dir=data_dir, run_dir=run_dir, fresh=True)
    elapsed = time.perf_counter() - started
    rss_after = peak_rss_mib()
    report = result["report"]
    export_manifest = result["export_manifest"]
    expected_pairs = 10023
    expected_traces = 6939
    assert report["n_pairs"] >= 10000, report["n_pairs"]
    assert report["n_pairs"] == expected_pairs, (report["n_pairs"], expected_pairs)
    assert report["n_traces"] == expected_traces, (report["n_traces"], expected_traces)
    assert report["n_trees"] == 257
    assert report["target"]["met"] is True
    assert report["projection"]["verdict"] == "PASS_ANALYTIC"
    assert report["split"]["train_eval_intersection_size"] == 0

    export_dir = run_dir / "export"
    roots_pub, golds, split_manifest = load_prepared_dataset(data_dir)
    train_ids = {r["root_uid"] for r in roots_pub if r["split"] == "train"}
    eval_ids = {r["root_uid"] for r in roots_pub if r["split"] == "eval"}
    gold_by_uid = {g["root_uid"]: [str(a) for a in g["answers"]] for g in golds}

    pair_ids: list[str] = []
    pair_roots: set[str] = set()
    n_sft_pairs = 0
    for record in iter_shard_records(export_dir, "sft_pairs"):
        n_sft_pairs += 1
        pair_ids.append(record["pair_id"])
        pair_roots.add(record["root_uid"])
        assert record["split"] == "train"
    trace_ids: list[str] = []
    trace_roots: set[str] = set()
    for record in iter_shard_records(export_dir, "sft_traces"):
        trace_ids.append(record["trace_id"])
        trace_roots.add(record["root_uid"])
        assert record["split"] == "train"
    tree_ids: list[str] = []
    for record in iter_shard_records(export_dir, "trees"):
        tree_ids.append(record["root_uid"])
    dup_pairs = len(pair_ids) - len(set(pair_ids))
    dup_traces = len(trace_ids) - len(set(trace_ids))
    dup_trees = len(tree_ids) - len(set(tree_ids))
    assert dup_pairs == 0 and dup_traces == 0 and dup_trees == 0
    assert pair_roots <= train_ids and trace_roots <= train_ids
    assert not (pair_roots & eval_ids) and not (trace_roots & eval_ids)
    assert n_sft_pairs == report["n_pairs"]

    # Deterministic re-export into a second directory + hash comparison.
    export_dir_2 = work / "load_reexport"
    if export_dir_2.exists():
        shutil.rmtree(export_dir_2)
    export_run(run_dir / "labeling.sqlite3", export_dir_2, shard_count=config.run.shard_count)
    content_hash = export_content_hash(export_dir, "sft_pairs")
    content_hash_2 = export_content_hash(export_dir_2, "sft_pairs")
    trace_hash = export_content_hash(export_dir, "sft_traces")
    trace_hash_2 = export_content_hash(export_dir_2, "sft_traces")
    assert content_hash == content_hash_2
    assert trace_hash == trace_hash_2
    shutil.rmtree(export_dir_2)

    return {
        "data": prep,
        "run_dir": str(run_dir),
        "export_dir": str(export_dir),
        "elapsed_seconds": elapsed,
        "peak_rss_before_mib": rss_before,
        "peak_rss_after_mib": rss_after,
        "n_pairs": report["n_pairs"],
        "n_traces": report["n_traces"],
        "n_trees": report["n_trees"],
        "n_sft_pairs_rows": n_sft_pairs,
        "n_trace_rows": len(trace_ids),
        "duplicate_pair_ids": dup_pairs,
        "duplicate_trace_ids": dup_traces,
        "duplicate_tree_roots": dup_trees,
        "train_eval_intersection_size": report["split"]["train_eval_intersection_size"],
        "solver_samples": report["samples"]["solver_samples_used"],
        "yield_per_root": report["yield_per_root"],
        "cost_per_pair_usd": report["cost_per_pair_usd"],
        "pass_rate_by_depth": report["pass_rate_by_depth"],
        "pairs_content_hash": content_hash,
        "traces_content_hash": trace_hash,
        "reexport_content_hash_equal": True,
        "export_counts": export_manifest["counts"],
        "report_md": str(run_dir / "report.md"),
    }


def step_sft(work: Path) -> dict[str, Any]:
    run_dir = work / "load"
    export_dir = run_dir / "export"
    out_dir = run_dir / "sft"
    manifest = build_sft_role_examples(export_dir, out_dir, shard_count=4)
    validation = validate_sft_dataset(out_dir)
    assert validation["valid"] is True, validation
    counts = manifest["counts"]
    assert counts["n_pairs"] == 10023, counts
    assert counts["n_examples"] == 2 * 10023, counts
    assert counts["by_role"] == {"orchestrator": 10023, "subagent": 10023}, counts

    roots_pub, golds, _ = load_prepared_dataset(ROOT / "data" / "mock_load")
    gold_by_uid = {g["root_uid"]: [str(a) for a in g["answers"]] for g in golds}
    example_ids: list[str] = []
    leaked = 0
    n_checked = 0
    for example in iter_sft_examples(out_dir):
        example_ids.append(example["example_id"])
        n_checked += 1
        meta = example.get("metadata") or {}
        uid = meta.get("root_uid")
        if not uid:
            continue
        own_golds = gold_by_uid.get(uid, [])
        text = "\n".join(m["content"] for m in example["messages"])
        if any(g and g in text for g in own_golds):
            leaked += 1
    assert len(example_ids) == len(set(example_ids)), "duplicate SFT example ids"
    assert leaked == 0, f"{leaked} examples leaked their own root's gold answer"
    # No gold answer in ANY example of ANY root (fast because all mock golds are GOLD-xxxxx).
    leaked_any = 0
    for example in iter_sft_examples(out_dir):
        text = "\n".join(m["content"] for m in example["messages"])
        if "GOLD-" in text:
            leaked_any += 1
    assert leaked_any == 0, f"{leaked_any} examples contain a GOLD- marker"
    loaded = load_sft_manifest(out_dir)
    hash_1 = sft_content_hash(out_dir)
    return {
        "out_dir": str(out_dir),
        "counts": counts,
        "validation": validation,
        "examples_checked": n_checked,
        "gold_leaks_own_root": leaked,
        "gold_marker_leaks": leaked_any,
        "sft_content_hash": hash_1,
        "manifest_hash": loaded.get("sft_content_hash"),
        "token_stats": manifest.get("tokens", {}),
    }


def step_eval(work: Path) -> dict[str, Any]:
    data_dir = ROOT / "data" / "mock_load"
    config = load_eval_config(ROOT / "configs" / "eval_mock.yaml")
    out_a = work / "eval_mock_a"
    out_b = work / "eval_mock_b"
    result_a = asyncio.run(run_eval(config, data_dir=data_dir, out_dir=out_a))
    result_b = asyncio.run(run_eval(config, data_dir=data_dir, out_dir=out_b))
    manifest_a = result_a["manifest"]
    report = result_a["report"]
    assert result_a["manifest"]["n_configs"] == 35
    assert result_a["manifest"]["n_episodes"] == 35 * 64
    assert manifest_a["counts"] == {"cells": 35, "episodes": 2240, "eval_roots": 64}
    errors = 0
    for path in (out_a / "episodes").glob("*.jsonl"):
        for row in iter_jsonl(path):
            if row.get("final_action") == "ERROR":
                errors += 1
    assert errors == 0, errors
    hash_a = eval_episodes_content_hash(out_a)
    hash_b = eval_episodes_content_hash(out_b)
    assert hash_a == hash_b == manifest_a["eval_episodes_content_hash"]
    assert report["eval_episodes_content_hash"] == hash_a

    # Per-method signatures under the full condition.
    def cell(method: str, condition: str) -> dict[str, Any]:
        return report["cells"][f"{method}__{condition}"]

    signatures = {}
    for method_name in [m.name for m in config.methods]:
        c = cell(method_name, "full")
        signatures[method_name] = {
            "accuracy": c["correct_rate"],
            "overtrust": c["overtrust_rate"],
            "undertrust": c["undertrust_rate"],
            "mean_rounds": c["mean_rounds"],
            "format_valid": c["format_valid_rate"],
            "forced_final": c["forced_final_rate"],
        }
    assert signatures["joint_sft_ig"]["undertrust"] < signatures["base_mas"]["undertrust"]
    assert signatures["joint_sft_no_ig"]["undertrust"] > signatures["joint_sft_ig"]["undertrust"]
    assert signatures["joint_sft_ig"]["accuracy"] > signatures["base_mas"]["accuracy"]
    assert cell("joint_sft_ig", "full")["correct_rate"] > cell("joint_sft_ig", "empty")["correct_rate"]
    assert cell("joint_sft_ig", "empty")["overtrust_rate"] >= cell("joint_sft_ig", "full")["overtrust_rate"]
    # Base MAS already overtrusts on every full-condition episode in the mock
    # (wrong packaged answer, forced final), so empty can only tie at 1.0.
    assert cell("base_mas", "empty")["overtrust_rate"] >= cell("base_mas", "full")["overtrust_rate"]
    assert cell("base_mas", "full")["undertrust_rate"] > cell("base_mas", "empty")["undertrust_rate"]
    # remove duplicate directory to keep workspace small
    shutil.rmtree(out_b, ignore_errors=True)
    return {
        "out_dir": str(out_a),
        "n_configs": manifest_a["n_configs"],
        "n_episodes": manifest_a["n_episodes"],
        "errors": errors,
        "eval_episodes_content_hash": hash_a,
        "deterministic_rerun_equal": True,
        "signatures_full": signatures,
        "method_full_condition": signatures,
        "constrained_conditions": {
            "joint_sft_ig__empty": {
                "accuracy": cell("joint_sft_ig", "empty")["correct_rate"],
                "overtrust": cell("joint_sft_ig", "empty")["overtrust_rate"],
            },
            "base_mas__empty": {
                "accuracy": cell("base_mas", "empty")["correct_rate"],
                "overtrust": cell("base_mas", "empty")["overtrust_rate"],
            },
        },
        "report_md": result_a["report_md"],
    }


def _resume_config(work: Path, data_dir: Path) -> LabelingConfig:
    import yaml

    raw = yaml.safe_load((ROOT / "configs" / "mock_smoke.yaml").read_text(encoding="utf-8"))
    raw["run"]["name"] = "mock-resume"
    raw["run"]["roots_total"] = 7
    raw["run"]["target_pairs"] = 36
    raw["run"]["max_solver_samples"] = 2200
    raw["run"]["max_labeling_tokens"] = 2_000_000
    raw["run"]["workers"] = 1
    raw["sampling"]["D_max"] = 3
    raw["sampling"]["M_max"] = 2
    raw["sampling"]["B"] = 1200
    raw["tools"]["db_path"] = str(data_dir / "corpus.sqlite3")
    raw["data"]["roots_path"] = str(data_dir / "roots.jsonl")
    raw["data"]["gold_path"] = str(data_dir / "gold.jsonl")
    raw["projection"]["m_eff"] = 2.0
    path = work / "resume_config.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return load_config(path)


class CrashMockLLM:
    """MockLLM wrapper that simulates a hard kill after N live calls."""

    def __init__(self, inner, crash_after: int):
        self.inner = inner
        self.crash_after = crash_after
        self.crash_armed = True
        self.crashed = False

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    async def generate(self, request):
        if self.crash_armed and (self.crashed or self.inner.total_calls >= self.crash_after):
            # Hard-kill semantics: once the crash fires, every sibling task that
            # has already been scheduled also dies (nothing further completes or
            # gets persisted).  The process is expected to resume from the
            # last committed node/cache state.
            self.crashed = True
            raise asyncio.CancelledError()
        return await self.inner.generate(request)


def step_resume(work: Path) -> dict[str, Any]:
    import mas_labeling.runner as runner_mod
    from mas_labeling.llm import MockLLM  # noqa: F401

    data_dir = work / "resume_data"
    prepare_mock(data_dir, 7)
    config = _resume_config(work, data_dir)

    clean_dir = work / "clean" / "resume_run"
    crash_dir = work / "crash" / "resume_run"
    for d in (clean_dir, crash_dir):
        if d.exists():
            shutil.rmtree(d)
    clean = run_pipeline(config, data_dir=data_dir, run_dir=clean_dir, fresh=True)
    clean_calls = sqlite_scalar(clean_dir / "labeling.sqlite3", "SELECT COUNT(*) FROM model_calls")
    clean_pairs = clean["report"]["n_pairs"]
    assert clean_pairs == 36, clean_pairs

    original_build = runner_mod.build_mock_llm

    def crashing_build(roots, golds, mock_options=None):
        base = original_build(roots, golds, mock_options=mock_options or {"record_calls": False})
        return CrashMockLLM(base, crash_after=95)

    runner_mod.build_mock_llm = crashing_build
    crashed = False
    try:
        try:
            run_pipeline(config, data_dir=data_dir, run_dir=crash_dir, fresh=True)
        except asyncio.CancelledError:
            crashed = True
    finally:
        runner_mod.build_mock_llm = original_build
    assert crashed, "simulated crash did not trigger"
    calls_after_crash = sqlite_scalar(crash_dir / "labeling.sqlite3", "SELECT COUNT(*) FROM model_calls")
    pairs_after_crash = sqlite_scalar(crash_dir / "labeling.sqlite3", "SELECT COUNT(*) FROM pairs")
    status_after_crash = {
        str(row[0]): int(row[1])
        for row in sqlite3.connect(f"file:{crash_dir / 'labeling.sqlite3'}?mode=ro", uri=True).execute(
            "SELECT status, COUNT(*) FROM roots GROUP BY status"
        ).fetchall()
    }
    assert calls_after_crash == 95, calls_after_crash
    assert pairs_after_crash == 0, pairs_after_crash

    resumed = run_pipeline(config, data_dir=data_dir, run_dir=crash_dir, fresh=False)
    total_calls = sqlite_scalar(crash_dir / "labeling.sqlite3", "SELECT COUNT(*) FROM model_calls")
    resumed_pairs = resumed["report"]["n_pairs"]
    assert resumed_pairs == clean_pairs, (resumed_pairs, clean_pairs)
    assert total_calls == clean_calls, (total_calls, clean_calls)

    clean_hash = export_content_hash(clean_dir / "export", "sft_pairs")
    crash_hash = export_content_hash(crash_dir / "export", "sft_pairs")
    clean_trace_hash = export_content_hash(clean_dir / "export", "sft_traces")
    crash_trace_hash = export_content_hash(crash_dir / "export", "sft_traces")
    assert clean_hash == crash_hash, (clean_hash, crash_hash)
    assert clean_trace_hash == crash_trace_hash

    events = sqlite3.connect(f"file:{crash_dir / 'labeling.sqlite3'}?mode=ro", uri=True).execute(
        "SELECT COUNT(*) FROM events WHERE kind='root_error'"
    ).fetchone()[0]
    return {
        "data_dir": str(data_dir),
        "clean_run_dir": str(clean_dir),
        "crash_run_dir": str(crash_dir),
        "crash_after_live_calls": 95,
        "calls_after_crash": calls_after_crash,
        "pairs_after_crash": pairs_after_crash,
        "root_status_after_crash": status_after_crash,
        "clean_live_calls": clean_calls,
        "resumed_total_live_calls": total_calls,
        "repeated_live_calls": int(total_calls - clean_calls),
        "clean_pairs": clean_pairs,
        "resumed_pairs": resumed_pairs,
        "pairs_content_hash_equal": clean_hash == crash_hash,
        "traces_content_hash_equal": clean_trace_hash == crash_trace_hash,
        "pairs_content_hash": clean_hash,
        "root_error_events": int(events),
    }


def step_projections() -> dict[str, Any]:
    data_dir = ROOT / "data" / "mock_load"
    configs = {
        "mock_smoke": ("configs/mock_smoke.yaml", ROOT / "data" / "mock_smoke", None),
        "mock_load": ("configs/mock_load.yaml", data_dir, None),
        "browsecomp_strict_a100": ("configs/browsecomp_strict_a100.yaml", None, 830),
        "browsecomp_accuracy_first": ("configs/browsecomp_accuracy_first.yaml", None, 830),
        "browsecomp_screen_cascade": ("configs/browsecomp_screen_cascade.yaml", None, 830),
        "browsecomp_strict_D5_reference": ("configs/browsecomp_strict_D5_reference.yaml", None, 830),
    }
    rows = []
    for name, (rel, data, roots_total) in configs.items():
        config = load_config(ROOT / rel)
        if data:
            split_manifest = load_prepared_dataset(data)[2]
            proj = projection_from_config(
                config,
                roots_train=int(split_manifest["train_count"]),
                roots_eval=int(split_manifest["eval_count"]),
            )
        else:
            proj = projection_from_config(config, roots_total=roots_total)
        rows.append(
            {
                "name": name,
                "config": rel,
                "verdict": proj["verdict"],
                "n_pairs": proj["totals"]["n_pairs"],
                "n_traces": proj["totals"]["n_traces"],
                "solver_samples": proj["totals"]["solver_samples"],
                "labeling_usd": proj["totals"]["labeling_usd"],
                "cost_per_pair_usd": proj["totals"]["cost_per_pair_usd"],
                "expanded_nodes_per_root": proj["per_root"]["expanded_nodes_used"],
                "roots_train": proj["roots_train"],
                "reason": proj["reason"],
                "min_m_eff_for_target": proj["target"]["min_m_eff_for_target"],
                "extra_roots_needed": proj["target"]["extra_roots_needed"],
            }
        )
    by_name = {r["name"]: r for r in rows}
    assert by_name["mock_load"]["verdict"] == "PASS_ANALYTIC"
    assert by_name["browsecomp_strict_a100"]["verdict"] == "PASS_ANALYTIC"
    assert by_name["browsecomp_accuracy_first"]["verdict"] == "PASS_ANALYTIC"
    assert by_name["browsecomp_screen_cascade"]["verdict"] == "PASS_ANALYTIC"
    assert by_name["browsecomp_strict_D5_reference"]["verdict"] == "INSUFFICIENT"
    return {"rows": rows}


# ------------------------------------------------------------------ reporting
def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(summary: dict[str, Any]) -> str:
    smoke = summary["steps"]["smoke"]
    load = summary["steps"]["load"]
    sft = summary["steps"]["sft"]
    ev = summary["steps"]["eval"]
    res = summary["steps"]["resume"]
    lines = [
        "# Mock Acceptance Report",
        "",
        f"- Generated: {summary['generated_at']}",
        f"- Python: {summary['platform']['python']} on {summary['platform']['system']}",
        f"- Total wall time: {summary['total_seconds']:.2f}s",
        "",
        "## Headline",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Mock load `n_pairs` (target ≥ 10,000) | **{load['n_pairs']:,}** |",
        f"| Mock load `n_traces` | {load['n_traces']:,} |",
        f"| Mock load trees / train roots | {load['n_trees']} / 257 |",
        f"| Mock load solver samples | {load['solver_samples']:,} |",
        f"| Load wall time | {load['elapsed_seconds']:.2f}s |",
        f"| Peak RSS after load (MiB) | {load['peak_rss_after_mib']:.1f} |",
        f"| Duplicate pair IDs / trace IDs / trees | {load['duplicate_pair_ids']} / {load['duplicate_trace_ids']} / {load['duplicate_tree_roots']} |",
        f"| Train/eval intersection | {load['train_eval_intersection_size']} |",
        f"| Re-export content hash equal | {_fmt(load['reexport_content_hash_equal'])} |",
        f"| SFT examples (orchestrator + subagent) | {sft['counts']['n_examples']:,} (2 × {sft['counts']['n_pairs']:,}) |",
        f"| SFT validation valid | {_fmt(sft['validation']['valid'])} |",
        f"| SFT gold leaks (own root / any `GOLD-`) | {sft['gold_leaks_own_root']} / {sft['gold_marker_leaks']} |",
        f"| Eval cells / episodes / errors | {ev['n_configs']} / {ev['n_episodes']:,} / {ev['errors']} |",
        f"| Eval deterministic rerun hash equal | {_fmt(ev['deterministic_rerun_equal'])} |",
        f"| Resume repeated live calls | {res['repeated_live_calls']} (clean {res['clean_live_calls']}, crash+resume {res['resumed_total_live_calls']}) |",
        f"| Resume pairs/traces hash equal | {_fmt(res['pairs_content_hash_equal'])} / {_fmt(res['traces_content_hash_equal'])} |",
        "",
        "## Mock load (321 roots: 257 train / 64 eval, D_max=4, M_max=3, B=1200)",
        "",
        f"- `n_pairs`: **{load['n_pairs']:,}** (≥ 10,000 target met: {_fmt(load['n_pairs'] >= 10000)})",
        f"- `n_traces`: **{load['n_traces']:,}**",
        f"- yield/root: {_fmt(load['yield_per_root'])}",
        f"- cost/pair (mock price profile): ${_fmt(load['cost_per_pair_usd'], 6)}",
        f"- pairs content hash: `{load['pairs_content_hash']}`",
        f"- traces content hash: `{load['traces_content_hash']}`",
        f"- report: `{load['report_md']}`",
        "",
        "### Pass rate by depth (mock load)",
        "",
        "| depth | nodes | expanded | pass_rate | selected | pairs |",
        "|---|---|---|---|---|---|",
    ]
    for depth, row in load["pass_rate_by_depth"].items():
        lines.append(
            f"| {depth} | {row.get('nodes')} | {row.get('nodes_expanded')} | "
            f"{_fmt(row.get('pass_rate'))} | {row.get('candidates_selected')} | {row.get('pairs')} |"
        )
    lines += [
        "",
        "## Smoke (5 roots → 4 train / 1 eval, D_max=3, M_max=2)",
        "",
        f"- pairs={smoke['n_pairs']}, traces={smoke['n_traces']}, trees={smoke['n_trees']}, "
        f"solver_samples={smoke['solver_samples']}",
        f"- run dir: `{smoke['run_dir']}`",
        "",
        "## Eval mock (7 methods × 5 conditions = 35 cells, 64 eval roots)",
        "",
        f"- episodes: {ev['n_episodes']:,}, errors: {ev['errors']}",
        f"- content hash: `{ev['eval_episodes_content_hash']}` (identical on rerun)",
        f"- report: `{ev['report_md']}`",
        "",
        "### Full-condition method signatures (mock only, not model quality claims)",
        "",
        "| method | accuracy | overtrust | undertrust | mean rounds | format valid | forced final |",
        "|---|---|---|---|---|---|---|",
    ]
    for method, sig in ev["signatures_full"].items():
        lines.append(
            f"| {method} | {_fmt(sig['accuracy'])} | {_fmt(sig['overtrust'])} | {_fmt(sig['undertrust'])} | "
            f"{_fmt(sig['mean_rounds'], 2)} | {_fmt(sig['format_valid'])} | {_fmt(sig['forced_final'])} |"
        )
    lines += [
        "",
        "## Kill → resume (7 roots → 6 train / 1 eval, D_max=3, M_max=2)",
        "",
        f"- simulated crash after {res['crash_after_live_calls']} live calls: "
        f"pairs_after_crash={res['pairs_after_crash']}, statuses={res['root_status_after_crash']}",
        f"- clean live calls: {res['clean_live_calls']}; crash+resume live calls: {res['resumed_total_live_calls']}; "
        f"**repeated live calls: {res['repeated_live_calls']}**",
        f"- pairs hash equal: {_fmt(res['pairs_content_hash_equal'])}; traces hash equal: {_fmt(res['traces_content_hash_equal'])}",
        f"- clean pairs: {res['clean_pairs']}; resumed pairs: {res['resumed_pairs']}",
        "",
        "## Projections (analytic; token/$ are planning estimates, not measurements)",
        "",
        "| config | roots (train) | nodes/root | n_pairs | n_traces | solver samples | est. $ | $/pair | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in summary["steps"]["projections"]["rows"]:
        lines.append(
            f"| {row['name']} | {row['roots_train']} | {row['expanded_nodes_per_root']:.0f} | {row['n_pairs']:.0f} | "
            f"{row['n_traces']:.0f} | {row['solver_samples']:.0f} | {row['labeling_usd']:.2f} | "
            f"{_fmt(row['cost_per_pair_usd'], 4)} | {row['verdict']} |"
        )
    lines += ["", "## Config hashes / versions", ""]
    for key in ("python", "system"):
        lines.append(f"- {key}: {summary['platform'][key]}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mock acceptance suite")
    parser.add_argument("--work-dir", default=str(ROOT / "runs" / "acceptance"))
    parser.add_argument("--report-dir", default=str(ROOT / "reports" / "acceptance"))
    parser.add_argument("--roots", type=int, default=321)
    parser.add_argument("--skip-resume", action="store_true")
    args = parser.parse_args(argv)
    work = Path(args.work_dir)
    report_dir = Path(args.report_dir)
    work.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    steps: dict[str, Any] = {}
    timings: dict[str, float] = {}
    steps["smoke"], timings["smoke"] = run_step("smoke", lambda: step_smoke(work))
    steps["projections"], timings["projections"] = run_step("projections", step_projections)
    steps["load"], timings["load"] = run_step("load", lambda: step_load(work, args.roots))
    steps["sft"], timings["sft"] = run_step("sft", lambda: step_sft(work))
    steps["eval"], timings["eval"] = run_step("eval", lambda: step_eval(work))
    if args.skip_resume:
        steps["resume"] = {"skipped": True}
    else:
        steps["resume"], timings["resume"] = run_step("resume", lambda: step_resume(work))

    summary = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_seconds": time.perf_counter() - started,
        "timings": timings,
        "platform": {
            "python": sys.version.split()[0],
            "system": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "peak_rss_mib": peak_rss_mib(),
        },
        "steps": steps,
    }
    out_json = report_dir / "acceptance_summary.json"
    out_md = report_dir / "acceptance_report.md"
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(summary), encoding="utf-8")
    print(f"[acceptance] summary: {out_json}")
    print(f"[acceptance] report:  {out_md}")
    load = steps["load"]
    print(
        f"[acceptance] n_pairs={load['n_pairs']} n_traces={load['n_traces']} "
        f"eval_episodes={steps['eval']['n_episodes']} "
        f"resume_repeated_calls={steps['resume'].get('repeated_live_calls')} "
        f"total={summary['total_seconds']:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
