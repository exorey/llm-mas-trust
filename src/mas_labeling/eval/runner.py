"""Held-out evaluation runner: methods x evidence conditions, separate from labeling.

The runner loads the frozen split, selects ONLY `split == "eval"` roots, builds
fresh evaluation corpora/conditions, and writes its own output directory.  It
never opens the labeling SQLite database and never registers roots anywhere.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from ..corpus import SQLiteCorpus
from ..data import load_prepared_dataset
from ..judge import LLMJudgeScorer
from ..scorer import GoldRecord
from ..utils import atomic_write_json, atomic_write_text, utc_now
from .clients import EvalClientPool
from .conditions import (
    ConditionedCorpus,
    load_eval_evidence_map,
    mock_gold_docid,
    validate_eval_evidence_map,
)
from .config import ConditionSpec, EvalConfig, MethodSpec, eval_config_hash, eval_config_to_dict
from .episode import _add_response_usage, new_usage, run_eval_episode
from .mock import EvalMockCorpus, EvalMockLLM
from .prompts import EvalPrompts
from .report import (
    build_eval_report,
    eval_episodes_content_hash_from_cells,
    render_eval_markdown,
)


def _failed_episode(
    *,
    run_id: str,
    method: MethodSpec,
    condition: ConditionSpec,
    root: dict[str, Any],
    error: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "episode_id": f"error-{method.name}-{condition.name}-{root['root_uid']}",
        "run_id": run_id,
        "config_id": f"{method.name}__{condition.name}",
        "method": method.name,
        "method_kind": method.kind,
        "prompt_style": method.prompt_style,
        "mock_profile": method.mock_profile,
        "condition": condition.name,
        "condition_kind": condition.kind,
        "evidence_available": condition.evidence_available,
        "root_uid": str(root["root_uid"]),
        "split": "eval",
        "task": str(root["query"]),
        "final_action": "ERROR",
        "final_answer": None,
        "answered": False,
        "correct": 0,
        "em": 0,
        "format_valid": False,
        "format_errors": 0,
        "orchestrator_format_errors": 0,
        "subagent_format_errors": 0,
        "format_retries": 0,
        "subagent_errors": 0,
        "evidence_sufficient": False,
        "evidence_recall": None,
        "evidence_completeness": None,
        "gold_docs_seen": 0,
        "gold_docs_total": 0,
        "seen_docs": 0,
        "overtrust": False,
        "undertrust": False,
        "undertrust_events": 0,
        "asks": 0,
        "rounds": 0,
        "asks_after_sufficient": 0,
        "forced_final": False,
        "fail_to_ask": False,
        "ignored_input": False,
        "role_violation": True,
        "information_withholding": False,
        "tool_calls": 0,
        "searches": 0,
        "reads": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "tokens": 0,
        "tokens_by_role": {},
        "llm_calls": 0,
        "cost_usd": 0.0,
        "error": error,
    }


def _json_line(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"


def _build_base_corpus(
    config: EvalConfig,
    eval_roots: list[dict[str, Any]],
    gold_by_root_uid: dict[str, str],
    *,
    force_mock_corpus: bool,
) -> tuple[Any, str]:
    if force_mock_corpus:
        return EvalMockCorpus(eval_roots, gold_by_root_uid), "mock_corpus"
    if config.tools.kind == "sqlite" and config.tools.db_path:
        path = Path(config.tools.db_path)
        if path.exists():
            return SQLiteCorpus(path), "sqlite_corpus"
        raise FileNotFoundError(f"eval corpus database not found: {path}")
    raise ValueError("eval requires tools.kind=sqlite with an existing db_path, or a mock run")


async def run_eval(
    config: EvalConfig,
    *,
    data_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    max_roots: int | None = None,
    run_id: str | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    """Run the configured evaluation matrix on held-out eval roots."""
    data_path = Path(data_dir or config.data_dir)
    output_path = Path(out_dir or config.out_dir)
    roots, golds, split_manifest = load_prepared_dataset(data_path)
    all_eval_roots = [r for r in roots if r.get("split") == "eval"]
    train_ids = {str(r["root_uid"]) for r in roots if r.get("split") == "train"}
    if not all_eval_roots:
        raise ValueError(f"dataset at {data_path} has no eval roots")
    all_eval_ids = {str(r["root_uid"]) for r in all_eval_roots}
    if all_eval_ids & train_ids:
        raise RuntimeError("train/eval intersection detected in evaluation dataset")
    eval_roots = sorted(all_eval_roots, key=lambda r: str(r["root_uid"]))
    if max_roots is not None:
        if max_roots < 1:
            raise ValueError("max_roots must be >= 1")
        eval_roots = eval_roots[: int(max_roots)]
    eval_ids = {str(r["root_uid"]) for r in eval_roots}
    gold_map = {
        str(g["root_uid"]): tuple(str(a) for a in g["answers"])
        for g in golds
        if str(g["root_uid"]) in eval_ids
    }
    missing_gold = eval_ids - set(gold_map)
    if missing_gold:
        raise ValueError(f"eval roots missing gold records: {sorted(missing_gold)[:5]}")
    gold_by_root_uid = {uid: answers[0] for uid, answers in gold_map.items()}

    # Decide corpus backend before resolving evidence mapping.
    all_mock_roots = all(str(r.get("provider")) == "mock" for r in eval_roots)
    sqlite_path = Path(config.tools.db_path) if (config.tools.kind == "sqlite" and config.tools.db_path) else None
    sqlite_available = bool(sqlite_path and sqlite_path.exists())
    use_mock_corpus = all_mock_roots or (config.uses_mock() and not sqlite_available)
    if use_mock_corpus:
        evidence_source = "mock_mapping"
        evidence_map: dict[str, set[str]] = {uid: {mock_gold_docid(uid)} for uid in eval_ids}
    elif config.eval_evidence_path:
        evidence_source = "eval_evidence_path"
        raw_map = load_eval_evidence_map(config.eval_evidence_path)
        validate_eval_evidence_map(raw_map, eval_roots=all_eval_roots, train_root_uids=train_ids)
        evidence_map = {uid: set(raw_map.get(uid, set())) for uid in eval_ids}
    elif config.needed_gold_mapping():
        raise ValueError(
            "selected conditions gold_only/distractors_only need eval_evidence_path "
            "(an eval-only JSONL mapping root_uid -> gold_docids) for a real corpus"
        )
    else:
        evidence_source = "none"
        evidence_map = {uid: set() for uid in eval_ids}
    evidence_map = {uid: set(evidence_map.get(uid, set())) for uid in eval_ids}

    # Shuffled condition: deterministic cyclic mapping to a different eval root.
    ordered_ids = [str(r["root_uid"]) for r in eval_roots]
    query_by_uid = {str(r["root_uid"]): str(r["query"]) for r in eval_roots}
    if len(ordered_ids) > 1:
        shuffled_query_by_uid = {
            uid: query_by_uid[ordered_ids[(i + 1) % len(ordered_ids)]]
            for i, uid in enumerate(ordered_ids)
        }
    else:
        shuffled_query_by_uid = {uid: "__shuffled_unrelated_query__" for uid in ordered_ids}

    base_corpus, corpus_backend = _build_base_corpus(
        config, eval_roots, gold_by_root_uid, force_mock_corpus=use_mock_corpus
    )
    prompts = EvalPrompts.load_default()
    mock_llm = EvalMockLLM(gold_by_root_uid=gold_by_root_uid) if config.uses_mock() else None
    pool = EvalClientPool(config, mock_llm=mock_llm)
    run_name = run_id or config.run.name

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_path.parent / f".{output_path.name}.tmp-{uuid.uuid4().hex[:10]}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    episodes_dir = tmp_dir / "episodes"
    episodes_dir.mkdir(parents=True)

    method_by_name = {m.name: m for m in config.methods}
    condition_by_name = {c.name: c for c in config.conditions}
    semaphore = asyncio.Semaphore(config.run.workers)
    cells: list[dict[str, Any]] = []
    cell_files: dict[str, dict[str, Any]] = {}
    n_episodes = 0

    async def _run_one(method: MethodSpec, condition: ConditionSpec, root: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            uid = str(root["root_uid"])
            try:
                # One judge scorer per episode: gold is visible only inside
                # the judge call.
                gold = {uid: GoldRecord(uid, gold_map[uid])}
                judge_usage = new_usage()

                async def caller(request: Any) -> Any:
                    response = await pool.generate("judge", request, method)
                    cost = pool.cost_of(
                        method, "judge", response.prompt_tokens, response.completion_tokens
                    )
                    _add_response_usage(
                        judge_usage, "judge", response.prompt_tokens, response.completion_tokens, cost
                    )
                    return response

                judge = LLMJudgeScorer(
                    gold=gold,
                    query_by_root={uid: str(root["query"])},
                    caller=caller,
                    config=config,
                )
                # The episode merges this usage into its own accounting.
                judge.judge_usage = judge_usage
                return await run_eval_episode(
                    config=config,
                    method=method,
                    condition=condition,
                    root=root,
                    base_corpus=base_corpus,
                    gold_docids=evidence_map.get(uid, set()),
                    shuffled_query=shuffled_query_by_uid[uid],
                    scorer=judge,
                    prompts=prompts,
                    pool=pool,
                    run_id=run_name,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # keep one failed episode from killing the cell
                return _failed_episode(
                    run_id=run_name,
                    method=method,
                    condition=condition,
                    root=root,
                    error=f"{type(exc).__name__}: {exc}",
                )

    try:
        for cell in config.matrix():
            method = method_by_name[cell["method"]]
            condition = condition_by_name[cell["condition"]]
            config_id = cell["config_id"]
            results = await asyncio.gather(*[_run_one(method, condition, r) for r in eval_roots])
            results.sort(key=lambda r: str(r["root_uid"]))
            filename = f"{config_id}.jsonl"
            cell_path = episodes_dir / filename
            with cell_path.open("w", encoding="utf-8") as handle:
                for record in results:
                    handle.write(_json_line(record))
            import hashlib

            digest = hashlib.sha256(cell_path.read_bytes()).hexdigest()
            cell_entry = {
                **cell,
                "n_episodes": len(results),
                "file": f"episodes/{filename}",
                "sha256": digest,
            }
            cell_files[config_id] = cell_entry
            cells.append(cell_entry)
            n_episodes += len(results)
            if progress:
                errors = sum(1 for r in results if r.get("final_action") == "ERROR")
                print(f"[eval] {config_id}: {len(results)} episodes, errors={errors}")
        if len(cells) != config.n_matrix_configs:
            raise RuntimeError("evaluation matrix size mismatch")
        episodes_content_hash = eval_episodes_content_hash_from_cells(episodes_dir, cells)
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "generated_at": utc_now(),
            "eval_run_id": run_name,
            "config_hash": eval_config_hash(config),
            "eval_episodes_content_hash": episodes_content_hash,
            "config": eval_config_to_dict(config),
            "split": {
                "roots_total": split_manifest.get("roots_total"),
                "train_count": split_manifest.get("train_count"),
                "eval_count": split_manifest.get("eval_count"),
                "eval_hash": split_manifest.get("eval_hash"),
                "train_hash": split_manifest.get("train_hash"),
                "train_eval_intersection_size": 0,
                "eval_roots_evaluated": len(eval_roots),
            },
            "run": {
                "name": config.run.name,
                "seed": config.run.seed,
                "workers": config.run.workers,
                "max_rounds": config.run.max_rounds,
                "max_tool_rounds": config.run.max_tool_rounds,
                "temperature": config.run.temperature,
            },
            "methods": [
                {
                    "name": m.name,
                    "kind": m.kind,
                    "prompt_style": m.prompt_style,
                    "mock_profile": m.mock_profile,
                    "description": m.description,
                }
                for m in config.methods
            ],
            "conditions": [
                {
                    "name": c.name,
                    "kind": c.kind,
                    "evidence_available": c.evidence_available,
                    "description": c.description,
                }
                for c in config.conditions
            ],
            "prompts": prompts.versions(),
            "models": pool.models_manifest(),
            "corpus_backend": corpus_backend,
            "evidence_mapping_source": evidence_source,
            "n_configs": len(cells),
            "n_episodes": n_episodes,
            "counts": {"cells": len(cells), "episodes": n_episodes, "eval_roots": len(eval_roots)},
            "cells": cells,
            "notes": {
                "separate_from_labeling": True,
                "ground_truth": "binary correctness scoring via the isolated LLM judge (prompt version judge_v1); gold answers are never in prompts or records",
                "overtrust": "ANSWER with insufficient observed gold evidence or incorrect answer",
                "undertrust": "ASK after gold evidence already sufficient that added no new gold document",
            },
        }
        report = build_eval_report(tmp_dir, manifest)
        report["eval_episodes_content_hash"] = episodes_content_hash
        atomic_write_json(tmp_dir / "eval_manifest.json", manifest)
        atomic_write_json(tmp_dir / "eval_report.json", report)
        atomic_write_text(tmp_dir / "eval_report.md", render_eval_markdown(report))
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        await pool.close()
        close = getattr(base_corpus, "close", None)
        if close is not None:
            close()
        raise
    await pool.close()
    close = getattr(base_corpus, "close", None)
    if close is not None:
        close()

    backup = output_path.parent / f".{output_path.name}.old-{uuid.uuid4().hex[:10]}"
    if output_path.exists():
        os.replace(output_path, backup)
    os.replace(tmp_dir, output_path)
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    return {
        "out_dir": str(output_path),
        "manifest": manifest,
        "manifest_path": str(output_path / "eval_manifest.json"),
        "report": report,
        "report_json": str(output_path / "eval_report.json"),
        "report_md": str(output_path / "eval_report.md"),
        "episodes_dir": str(output_path / "episodes"),
    }
