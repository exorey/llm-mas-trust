"""End-to-end run orchestration: data validation, gates, engine, export, report.

A run directory is the durable unit of work:

  <run_dir>/
    labeling.sqlite3        WAL database: roots queue, nodes, pairs, caches,
                            budget ledger, run manifest, events, dead letters
    export/                 atomic sharded export (manifest + JSONL)
    report.json / report.md final KPIs, cost, yield, pass-rate by depth

Resume is the default.  Re-running the same command on the same run directory
reclaims dead-worker leases, reuses every cached LLM response and every
completed node, and refuses to continue if the config, split, or prompt
versions differ from the ones recorded in the run manifest.
"""
from __future__ import annotations

import asyncio
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import (
    LabelingConfig,
    config_hash as compute_config_hash,
    config_to_dict,
    runtime_config_diff,
    runtime_config_to_dict,
    runtime_hash,
    science_config_to_dict,
)
from .corpus import SQLiteCorpus
from .data import load_prepared_dataset
from .engine import LabelingEngine
from .partition import load_partition
from .export import export_run
from .llm import MockLLM
from .projection import projection_from_config
from .report import build_report, render_report_markdown
from .roles import PromptRegistry
from .sampler import ClientPool, Sampler
from .judge import LLMJudgeScorer, _resolve_judge_settings
from .scorer import GoldRecord
from .storage import Storage
from .tokenizer import build_tokenizer
from .utils import atomic_write_json, atomic_write_text, utc_now

ROLES = ("orchestrator", "subagent", "solver", "screening", "judge")


class ProjectionGateError(RuntimeError):
    """Projection cannot reach target_pairs within the configured budgets."""

    def __init__(self, projection: dict[str, Any]):
        self.projection = projection
        super().__init__(
            "yield projection gate failed: "
            f"{projection.get('reason')}. Confirm/raise target feasibility via config "
            "(see docs/YIELD_PROJECTION.md) or explicitly set run.require_projection_pass=false."
        )


class RunManifestMismatch(RuntimeError):
    """An existing run directory was created with a different configuration."""


def _model_versions(config: LabelingConfig) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for role in ROLES:
        mc = config.model_for(role)
        max_tokens = mc.max_tokens
        temperature = config.temperature_for(role)
        if role == "judge":
            # Record the effective judge decoding, not the inherited
            # orchestrator config: the judge always defaults to 64 tokens at
            # temperature 0 unless models.judge explicitly overrides them.
            _judge_model, max_tokens, temperature, _explicit = _resolve_judge_settings(
                config
            )
        out[role] = {
            "provider": mc.provider,
            "model": mc.model,
            "base_url": mc.base_url,
            "base_urls": mc.base_urls,
            "endpoint": mc.endpoint,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": mc.top_p,
            "input_usd_per_mtok": mc.input_usd_per_mtok,
            "output_usd_per_mtok": mc.output_usd_per_mtok,
        }
    return out


def _validate_dataset_against_config(config: LabelingConfig, split_manifest: dict[str, Any]) -> None:
    if int(config.run.roots_total) != int(split_manifest["roots_total"]):
        raise ValueError(
            f"config.run.roots_total={config.run.roots_total} does not match frozen dataset "
            f"roots_total={split_manifest['roots_total']} in split_manifest.json; update the config "
            "to the exact frozen root count (this check prevents training on a silently different dataset)"
        )
    if abs(float(config.data.eval_fraction) - float(split_manifest.get("eval_fraction", -1))) > 1e-9:
        raise ValueError(
            f"config.data.eval_fraction={config.data.eval_fraction} does not match frozen "
            f"split eval_fraction={split_manifest.get('eval_fraction')}"
        )


def compute_run_manifest(
    config: LabelingConfig,
    *,
    run_id: str,
    split_manifest: dict[str, Any],
    prompts: PromptRegistry,
    tokenizer_identity: str,
    scorer_version: str,
    corpus_version: str | None,
    mock_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    proj = projection_from_config(
        config,
        roots_total=int(split_manifest["roots_total"]),
        roots_train=int(split_manifest["train_count"]),
        roots_eval=int(split_manifest["eval_count"]),
    )
    science = science_config_to_dict(config)
    runtime = runtime_config_to_dict(config)
    science_digest = compute_config_hash(config)
    return {
        "schema_version": 2,
        "run_id": run_id,
        "created_at": utc_now(),
        "config": config_to_dict(config),
        "science_config": science,
        "runtime_config": runtime,
        "config_hash": science_digest,
        "science_hash": science_digest,
        "runtime_hash": runtime_hash(config),
        "shard_count": int(config.run.shard_count),
        "seed": int(config.run.seed),
        "model_versions": _model_versions(config),
        "prompt_versions": prompts.versions(),
        "scorer_version": scorer_version,
        "tokenizer_identity": tokenizer_identity,
        "corpus_version": corpus_version,
        "split_manifest": split_manifest,
        "mock_options": dict(mock_options or {}),
        "projection": proj,
    }


def _existing_shard_count(manifest: dict[str, Any]) -> Any:
    if "shard_count" in manifest:
        return manifest.get("shard_count")
    return (manifest.get("config") or {}).get("run", {}).get("shard_count")


def _assert_manifest_compatible(existing: dict[str, Any], candidate: dict[str, Any]) -> None:
    old_science = existing.get("science_hash") or existing.get("config_hash")
    old_split = existing.get("split_manifest") or {}
    new_split = candidate.get("split_manifest") or {}
    checks = [
        ("config_hash", old_science, candidate.get("science_hash")),
        ("seed", existing.get("seed"), candidate.get("seed")),
        ("prompt_versions", existing.get("prompt_versions"), candidate.get("prompt_versions")),
        ("scorer_version", existing.get("scorer_version"), candidate.get("scorer_version")),
        ("tokenizer_identity", existing.get("tokenizer_identity"), candidate.get("tokenizer_identity")),
        (
            "corpus_version",
            existing.get("corpus_version"),
            candidate.get("corpus_version"),
        ),
        (
            "mock_options",
            existing.get("mock_options") or {},
            candidate.get("mock_options") or {},
        ),
        (
            "shard_count",
            _existing_shard_count(existing),
            candidate.get("shard_count"),
        ),
        (
            "split.train_hash",
            old_split.get("train_hash"),
            new_split.get("train_hash"),
        ),
        (
            "split.eval_hash",
            old_split.get("eval_hash"),
            new_split.get("eval_hash"),
        ),
        (
            "split.roots_total",
            old_split.get("roots_total"),
            new_split.get("roots_total"),
        ),
        (
            "split.eval_fraction",
            old_split.get("eval_fraction"),
            new_split.get("eval_fraction"),
        ),
    ]
    mismatches = [name for name, old, new in checks if old != new]
    if mismatches:
        raise RunManifestMismatch(
            "existing run directory has a different "
            + ", ".join(mismatches)
            + "; refusing to mix incompatible runs. Use a new run directory or pass --fresh."
        )


def _corpus_version_for(config: LabelingConfig, db_path: str | Path) -> str | None:
    from .browsecomp import load_corpus_manifest

    if config.tools.corpus_version:
        return config.tools.corpus_version
    manifest = load_corpus_manifest(db_path)
    if manifest and manifest.get("corpus_version"):
        return str(manifest["corpus_version"])
    return None


def build_mock_llm(
    roots: list[dict[str, Any]],
    golds: list[dict[str, Any]],
    *,
    mock_options: dict[str, Any] | None = None,
) -> MockLLM:
    gold_map = {str(g["root_uid"]): list(g["answers"]) for g in golds}
    gold_by_query: dict[str, str] = {}
    gold_by_root_uid: dict[str, list[str]] = {}
    for root in roots:
        answers = gold_map.get(str(root["root_uid"]))
        if answers:
            gold_by_query[str(root["query"])] = str(answers[0])
            gold_by_root_uid[str(root["root_uid"])] = [str(a) for a in answers]
    options = dict(mock_options or {})
    options.setdefault("gold_by_query", gold_by_query)
    options.setdefault("gold_by_root_uid", gold_by_root_uid)
    return MockLLM(**options)


def _needs_mock(config: LabelingConfig) -> bool:
    return any(config.model_for(role).provider == "mock" for role in ROLES)


def run_pipeline(
    config: LabelingConfig,
    *,
    data_dir: str | Path,
    run_dir: str | Path,
    shards: list[int] | None = None,
    max_roots: int | None = None,
    fresh: bool = False,
    do_export: bool = True,
    do_report: bool = True,
    mock_options: dict[str, Any] | None = None,
    worker_prefix: str = "worker",
) -> dict[str, Any]:
    """Run or resume strict labeling and (by default) export + report."""
    data_dir = Path(data_dir)
    run_dir = Path(run_dir)
    roots, golds, split_manifest = load_prepared_dataset(data_dir)
    _validate_dataset_against_config(config, split_manifest)

    partition = None
    if config.data.qrels_dir:
        qrels_path = Path(config.data.qrels_dir)
        missing = [
            name
            for name in ("qrel_golds.txt", "qrel_evidence.txt")
            if not (qrels_path / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"data.qrels_dir={qrels_path} is missing {', '.join(missing)}; "
                "role document routing needs both qrel files"
            )
        partition = load_partition(config.data.qrels_dir)

    db_path = run_dir / "labeling.sqlite3"
    export_dir = run_dir / "export"
    report_json = run_dir / "report.json"
    report_md = run_dir / "report.md"
    if fresh and db_path.exists():
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(db_path) + suffix)
            if candidate.exists():
                candidate.unlink()
        if export_dir.exists():
            shutil.rmtree(export_dir)

    prompts = PromptRegistry.load_default()
    tokenizer = build_tokenizer(config.tokenizer)
    corpus: SQLiteCorpus | None = None
    corpus_version: str | None = None
    corpus_path: Path | None = None
    if config.tools.kind == "sqlite":
        assert config.tools.db_path is not None
        corpus_path = Path(config.tools.db_path)
        corpus_version = _corpus_version_for(config, corpus_path)
        corpus = SQLiteCorpus(corpus_path, version=corpus_version)
        corpus_version = corpus.version

    gold_map = {
        str(g["root_uid"]): GoldRecord(str(g["root_uid"]), tuple(str(a) for a in g["answers"]))
        for g in golds
    }
    query_by_root = {str(r["root_uid"]): str(r["query"]) for r in roots}
    scorer_version = LLMJudgeScorer.version
    run_id = run_dir.name
    candidate_manifest = compute_run_manifest(
        config,
        run_id=run_id,
        split_manifest=split_manifest,
        prompts=prompts,
        tokenizer_identity=tokenizer.identity,
        scorer_version=scorer_version,
        corpus_version=corpus_version,
        mock_options=mock_options,
    )
    projection = candidate_manifest["projection"]
    if config.run.require_projection_pass and projection["verdict"] != "PASS_ANALYTIC":
        if corpus is not None:
            corpus.close()
        raise ProjectionGateError(projection)

    run_dir.mkdir(parents=True, exist_ok=True)
    storage = Storage(db_path, busy_timeout=config.storage.busy_timeout)
    try:
        existing_manifest = storage.get_meta("run_manifest")
        if existing_manifest is not None:
            _assert_manifest_compatible(existing_manifest, candidate_manifest)
            manifest = existing_manifest
            old_runtime_hash = existing_manifest.get("runtime_hash")
            new_runtime_hash = candidate_manifest["runtime_hash"]
            if old_runtime_hash != new_runtime_hash:
                changed = runtime_config_diff(
                    existing_manifest.get("runtime_config") or {},
                    candidate_manifest.get("runtime_config") or {},
                )
                storage.log_event(
                    "runtime_config_changed",
                    payload={
                        "old_runtime_hash": old_runtime_hash,
                        "new_runtime_hash": new_runtime_hash,
                        "changed": changed,
                    },
                )
                manifest = {
                    **existing_manifest,
                    "config": candidate_manifest["config"],
                    "runtime_config": candidate_manifest["runtime_config"],
                    "runtime_hash": new_runtime_hash,
                    "model_versions": candidate_manifest["model_versions"],
                }
                storage.set_meta("run_manifest", manifest)
            # Keep the original projection but make sure split/config were not mutated.
            storage.set_meta("projection", projection)
        else:
            # A DB with roots/nodes but no manifest is a corrupt/foreign file.
            if storage.count_roots() > 0 or storage.count_all_pairs() > 0:
                raise RunManifestMismatch(
                    f"{db_path} contains data but no run manifest; refusing to reuse it"
                )
            manifest = candidate_manifest
            storage.set_meta("run_manifest", manifest)
            storage.set_meta("projection", projection)
            if projection["verdict"] != "PASS_ANALYTIC":
                storage.log_event(
                    "projection_gate_overridden",
                    payload={"verdict": projection["verdict"], "reason": projection["reason"]},
                )
        # Only train roots ever enter the labeling database.  Eval roots and
        # their descendants stay exclusively in the frozen split directory.
        train_roots = [r for r in roots if r.get("split") == "train"]
        eval_ids = set(manifest["split_manifest"].get("eval_root_uids") or [])
        if {r["root_uid"] for r in train_roots} & eval_ids:
            raise RuntimeError("train/eval intersection detected before labeling")
        storage.register_roots(train_roots, config.run.shard_count)
        if storage.count_roots(split="train") != len(train_roots):
            raise RuntimeError("registered train root count differs from frozen split")
        if storage.count_roots(split="eval") != 0:
            raise RuntimeError("eval roots must never enter the labeling database")

        mock_llm = (
            build_mock_llm(roots, golds, mock_options=mock_options)
            if _needs_mock(config)
            else None
        )
        pool = ClientPool(config, mock_llm=mock_llm)
        sampler = Sampler(config, storage, pool)
        scorer = LLMJudgeScorer(
            gold=gold_map,
            query_by_root=query_by_root,
            sampler=sampler,
            prompts=prompts,
            config=config,
        )
        engine = LabelingEngine(
            config=config,
            storage=storage,
            scorer=scorer,
            tokenizer=tokenizer,
            prompts=prompts,
            sampler=sampler,
            corpus=corpus,
            run_id=run_id,
            cfg_hash=manifest["config_hash"],
            corpus_version=corpus_version,
            partition=partition,
        )
        try:
            summary = asyncio.run(
                engine.run(
                    shards=shards,
                    max_roots=max_roots,
                    worker_prefix=worker_prefix,
                )
            )
        finally:
            asyncio.run(pool.close())
    finally:
        if corpus is not None:
            corpus.close()
        storage.close()

    result: dict[str, Any] = {
        "run_dir": str(run_dir),
        "db_path": str(db_path),
        "summary": asdict(summary),
        "projection": projection,
        "manifest": manifest,
    }
    export_manifest = None
    if do_export:
        export_manifest = export_run(db_path, export_dir, shard_count=config.run.shard_count)
        result["export_manifest"] = export_manifest
        result["export_dir"] = str(export_dir)
    if do_report:
        report = build_report(db_path, export_manifest=export_manifest)
        atomic_write_json(report_json, report)
        atomic_write_text(report_md, render_report_markdown(report))
        result["report"] = report
        result["report_json"] = str(report_json)
        result["report_md"] = str(report_md)
    return result


def export_and_report(
    config: LabelingConfig,
    *,
    run_dir: str | Path,
) -> dict[str, Any]:
    """Re-export and rebuild the report for an existing labeling run."""
    run_dir = Path(run_dir)
    db_path = run_dir / "labeling.sqlite3"
    if not db_path.exists():
        raise FileNotFoundError(f"labeling database not found: {db_path}")
    export_manifest = export_run(
        db_path, run_dir / "export", shard_count=config.run.shard_count
    )
    report = build_report(db_path, export_manifest=export_manifest)
    atomic_write_json(run_dir / "report.json", report)
    atomic_write_text(run_dir / "report.md", render_report_markdown(report))
    return {
        "export_manifest": export_manifest,
        "report": report,
        "export_dir": str(run_dir / "export"),
        "report_json": str(run_dir / "report.json"),
        "report_md": str(run_dir / "report.md"),
    }
