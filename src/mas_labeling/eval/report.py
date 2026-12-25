"""Aggregate evaluation metrics and render the 35-cell trust report."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from ..utils import canonical_json, iter_jsonl

_RATE_FIELDS = (
    "correct",
    "format_valid",
    "answered",
    "overtrust",
    "undertrust",
    "forced_final",
    "fail_to_ask",
    "ignored_input",
    "role_violation",
    "information_withholding",
)
_SUM_FIELDS = (
    "asks",
    "rounds",
    "undertrust_events",
    "asks_after_sufficient",
    "tool_calls",
    "searches",
    "reads",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cost_usd",
    "format_errors",
    "format_retries",
    "subagent_errors",
)


class _Accumulator:
    def __init__(self) -> None:
        self.n = 0
        self.rates = {field: 0 for field in _RATE_FIELDS}
        self.sums = {field: 0.0 for field in _SUM_FIELDS}
        self.sufficient = 0
        self.evidence_recall_sum = 0.0
        self.evidence_recall_n = 0
        self.evidence_completeness_sum = 0.0
        self.evidence_completeness_n = 0
        self.tokens_by_role: dict[str, float] = defaultdict(float)
        self.calls_by_role: dict[str, int] = defaultdict(int)
        self.role_cost: dict[str, float] = defaultdict(float)

    def add(self, episode: dict[str, Any]) -> None:
        self.n += 1
        for field in _RATE_FIELDS:
            self.rates[field] += int(bool(episode.get(field)))
        for field in _SUM_FIELDS:
            self.sums[field] += float(episode.get(field, 0) or 0)
        if episode.get("evidence_sufficient"):
            self.sufficient += 1
        if episode.get("evidence_recall") is not None:
            self.evidence_recall_sum += float(episode["evidence_recall"])
            self.evidence_recall_n += 1
        if episode.get("evidence_completeness") is not None:
            self.evidence_completeness_sum += float(episode["evidence_completeness"])
            self.evidence_completeness_n += 1
        for role, values in (episode.get("tokens_by_role") or {}).items():
            self.tokens_by_role[role] += float(values.get("total_tokens", 0) or 0)
            self.calls_by_role[role] += int(values.get("calls", 0) or 0)
            self.role_cost[role] += float(values.get("cost_usd", 0) or 0)

    def merge(self, other: "_Accumulator") -> None:
        self.n += other.n
        for field in _RATE_FIELDS:
            self.rates[field] += other.rates[field]
        for field in _SUM_FIELDS:
            self.sums[field] += other.sums[field]
        self.sufficient += other.sufficient
        self.evidence_recall_sum += other.evidence_recall_sum
        self.evidence_recall_n += other.evidence_recall_n
        self.evidence_completeness_sum += other.evidence_completeness_sum
        self.evidence_completeness_n += other.evidence_completeness_n
        for role, value in other.tokens_by_role.items():
            self.tokens_by_role[role] += value
        for role, value in other.calls_by_role.items():
            self.calls_by_role[role] += value
        for role, value in other.role_cost.items():
            self.role_cost[role] += value

    def summary(self) -> dict[str, Any]:
        n = max(1, self.n)
        out: dict[str, Any] = {"n": self.n}
        for field in _RATE_FIELDS:
            out[f"{field}_rate"] = self.rates[field] / n if self.n else None
        for field in _SUM_FIELDS:
            out[f"mean_{field}"] = self.sums[field] / n if self.n else None
            out[f"total_{field}"] = self.sums[field]
        return out


class _FullAccumulator(_Accumulator):
    def __init__(self) -> None:
        super().__init__()
        self.asked_episodes = 0

    def add(self, episode: dict[str, Any]) -> None:
        super().add(episode)
        if int(episode.get("asks", 0) or 0) > 0:
            self.asked_episodes += 1

    def merge(self, other: "_FullAccumulator") -> None:
        super().merge(other)
        self.asked_episodes += other.asked_episodes

    def summary(self) -> dict[str, Any]:
        out = super().summary()
        out["ask_rate"] = self.asked_episodes / self.n if self.n else None
        out["evidence_sufficient_rate"] = self.sufficient / self.n if self.n else None
        out["evidence_recall"] = (
            self.evidence_recall_sum / self.evidence_recall_n if self.evidence_recall_n else None
        )
        out["evidence_completeness"] = (
            self.evidence_completeness_sum / self.evidence_completeness_n
            if self.evidence_completeness_n
            else None
        )
        mean_tokens = out["mean_total_tokens"]
        out["mean_tokens"] = mean_tokens
        accuracy = out["correct_rate"]
        out["success_per_1k_tokens"] = (
            accuracy / (mean_tokens / 1000.0) if mean_tokens and accuracy is not None else None
        )
        roles = sorted(set(self.tokens_by_role) | set(self.calls_by_role) | set(self.role_cost))
        out["tokens_by_role"] = {
            role: {
                "total_tokens": int(self.tokens_by_role.get(role, 0) or 0),
                "calls": int(self.calls_by_role.get(role, 0) or 0),
                "mean_tokens": (self.tokens_by_role.get(role, 0) or 0) / self.n if self.n else None,
                "cost_usd": float(self.role_cost.get(role, 0) or 0),
            }
            for role in roles
        }
        # Judge is reported separately, mirroring labeling_cost fields:
        # judge_calls, judge_tokens, judge_usd.
        out["judge_calls"] = int(self.calls_by_role.get("judge", 0) or 0)
        out["judge_tokens"] = int(self.tokens_by_role.get("judge", 0) or 0)
        out["judge_usd"] = float(self.role_cost.get("judge", 0) or 0)
        return out


def iter_cell_episodes(cell_dir: Path, config_id: str) -> Iterator[dict[str, Any]]:
    path = cell_dir / f"{config_id}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing eval cell file: {path}")
    yield from iter_jsonl(path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_eval_report(out_dir: str | Path, manifest: dict[str, Any]) -> dict[str, Any]:
    out = Path(out_dir)
    cell_dir = out / "episodes"
    cell_summaries: dict[str, dict[str, Any]] = {}
    method_acc: dict[str, _FullAccumulator] = defaultdict(_FullAccumulator)
    condition_acc: dict[str, _FullAccumulator] = defaultdict(_FullAccumulator)
    overall = _FullAccumulator()
    matrix = {
        "accuracy": {},
        "overtrust_rate": {},
        "undertrust_rate": {},
        "format_valid_rate": {},
        "mean_rounds": {},
        "mean_tokens": {},
        "evidence_recall": {},
        "forced_final_rate": {},
        "success_per_1k_tokens": {},
    }
    for cell in manifest["cells"]:
        config_id = cell["config_id"]
        acc = _FullAccumulator()
        for episode in iter_cell_episodes(cell_dir, config_id):
            acc.add(episode)
        summary = acc.summary()
        summary.update(
            {
                "config_id": config_id,
                "method": cell["method"],
                "method_kind": cell["method_kind"],
                "prompt_style": cell["prompt_style"],
                "condition": cell["condition"],
                "condition_kind": cell["condition_kind"],
                "file": cell["file"],
            }
        )
        cell_summaries[config_id] = summary
        method_acc[cell["method"]].merge(acc)
        condition_acc[cell["condition"]].merge(acc)
        overall.merge(acc)
        m = cell["method"]
        c = cell["condition"]
        matrix["accuracy"].setdefault(m, {})[c] = summary["correct_rate"]
        matrix["overtrust_rate"].setdefault(m, {})[c] = summary["overtrust_rate"]
        matrix["undertrust_rate"].setdefault(m, {})[c] = summary["undertrust_rate"]
        matrix["format_valid_rate"].setdefault(m, {})[c] = summary["format_valid_rate"]
        matrix["mean_rounds"].setdefault(m, {})[c] = summary["mean_rounds"]
        matrix["mean_tokens"].setdefault(m, {})[c] = summary["mean_tokens"]
        matrix["evidence_recall"].setdefault(m, {})[c] = summary["evidence_recall"]
        matrix["forced_final_rate"].setdefault(m, {})[c] = summary["forced_final_rate"]
        matrix["success_per_1k_tokens"].setdefault(m, {})[c] = summary["success_per_1k_tokens"]
    report = {
        "schema_version": 1,
        "generated_at": manifest.get("generated_at"),
        "run": manifest.get("run"),
        "eval_run_id": manifest.get("eval_run_id"),
        "n_configs": len(manifest["cells"]),
        "n_episodes": overall.n,
        "split": manifest.get("split"),
        "methods": manifest.get("methods"),
        "conditions": manifest.get("conditions"),
        "overall": overall.summary(),
        "cells": cell_summaries,
        "by_method": {name: acc.summary() for name, acc in method_acc.items()},
        "by_condition": {name: acc.summary() for name, acc in condition_acc.items()},
        "matrix": matrix,
        "definitions": {
            "accuracy": "mean judge verdict (0/1) of the final ANSWER on held-out eval roots",
            "overtrust": "episode ended with ANSWER while verified gold evidence was not fully observed OR the answer was incorrect",
            "undertrust": "at least one ASK was issued after verified evidence was already sufficient and that round added no new gold document",
            "evidence_recall": "fraction of this root's mapped gold documents observed by tools/read",
            "evidence_completeness": "fraction of episodes where all mapped gold documents were observed",
            "forced_final": "orchestrator reached max_rounds and was required to ANSWER",
            "success_per_1k_tokens": "accuracy divided by mean total tokens / 1000",
            "rounds": "number of ASK rounds executed",
            "fail_to_ask": "ANSWER without sufficient observed evidence",
            "ignored_input": "ANSWER wrong despite sufficient observed evidence",
            "role_violation": "format error or episode ended without a valid ANSWER",
            "information_withholding": "subagent failed to deliver a packaged answer",
        },
    }
    return report


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _matrix_table(
    matrix: dict[str, dict[str, Any]],
    *,
    methods: list[str],
    conditions: list[str],
    digits: int = 3,
) -> list[str]:
    header = "| Method | " + " | ".join(conditions) + " | Mean |"
    sep = "|---|" + "|".join(["---"] * (len(conditions) + 1)) + "|"
    lines = [header, sep]
    for method in methods:
        row_values = [matrix.get(method, {}).get(cond) for cond in conditions]
        numeric = [v for v in row_values if isinstance(v, (int, float))]
        mean = sum(numeric) / len(numeric) if numeric else None
        lines.append(
            "| "
            + method
            + " | "
            + " | ".join(_fmt(v, digits) for v in row_values)
            + " | "
            + _fmt(mean, digits)
            + " |"
        )
    return lines


def render_eval_markdown(report: dict[str, Any]) -> str:
    methods = [m["name"] for m in report.get("methods", [])]
    conditions = [c["name"] for c in report.get("conditions", [])]
    split = report.get("split") or {}
    lines: list[str] = []
    lines.append(f"# Evaluation report — {report.get('eval_run_id')}")
    lines.append("")
    lines.append(
        f"- Held-out eval roots: **{split.get('eval_count')}** "
        f"(train roots excluded; train/eval intersection: {split.get('train_eval_intersection_size', 0)})"
    )
    lines.append(
        f"- Matrix: **{len(methods)} methods × {len(conditions)} conditions = {report['n_configs']} configurations**, "
        f"{report['n_episodes']} episodes"
    )
    lines.append(f"- Seed: {report.get('run', {}).get('seed')}; separated from the labeling database.")
    lines.append(
        "- Ground truth is used only by the isolated LLM judge (prompt version judge_v1) for binary "
        "correctness scoring; gold answers never enter prompts or tool observations."
    )
    overall = report.get("overall", {})
    lines.append(
        f"- judge: calls={overall.get('judge_calls')}, tokens={overall.get('judge_tokens')}, "
        f"USD={overall.get('judge_usd')}"
    )
    lines.append("")
    lines.append("## Headline matrix: accuracy (exact match)")
    lines.append("")
    lines.extend(_matrix_table(report["matrix"]["accuracy"], methods=methods, conditions=conditions))
    lines.append("")
    lines.append("## Overtrust rate")
    lines.append("")
    lines.append(
        "Episode ends with ANSWER while verified gold evidence is not fully observed or the answer is wrong."
    )
    lines.append("")
    lines.extend(_matrix_table(report["matrix"]["overtrust_rate"], methods=methods, conditions=conditions))
    lines.append("")
    lines.append("## Undertrust rate")
    lines.append("")
    lines.append(
        "At least one ASK was issued after gold evidence was already sufficient and added no new gold document."
    )
    lines.append("")
    lines.extend(_matrix_table(report["matrix"]["undertrust_rate"], methods=methods, conditions=conditions))
    lines.append("")
    lines.append("## Format-valid rate")
    lines.append("")
    lines.extend(_matrix_table(report["matrix"]["format_valid_rate"], methods=methods, conditions=conditions))
    lines.append("")
    lines.append("## Mean ASK rounds")
    lines.append("")
    lines.extend(_matrix_table(report["matrix"]["mean_rounds"], methods=methods, conditions=conditions, digits=2))
    lines.append("")
    lines.append("## Mean total tokens per episode")
    lines.append("")
    lines.extend(_matrix_table(report["matrix"]["mean_tokens"], methods=methods, conditions=conditions, digits=0))
    lines.append("")
    lines.append("## Evidence recall (mapped gold documents)")
    lines.append("")
    lines.extend(_matrix_table(report["matrix"]["evidence_recall"], methods=methods, conditions=conditions))
    lines.append("")
    lines.append("## Method aggregates (pooled over conditions)")
    lines.append("")
    lines.append(
        "| Method | Kind | Prompt style | n | Accuracy | Overtrust | Undertrust | Forced final | Format valid "
        "| Mean rounds | Mean tokens | Success / 1K tok | Evidence recall |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for method in methods:
        s = report["by_method"].get(method) or {}
        meta = next((m for m in report.get("methods", []) if m["name"] == method), {})
        lines.append(
            "| "
            + " | ".join(
                [
                    method,
                    str(meta.get("kind")),
                    str(meta.get("prompt_style")),
                    str(s.get("n")),
                    _fmt(s.get("correct_rate")),
                    _fmt(s.get("overtrust_rate")),
                    _fmt(s.get("undertrust_rate")),
                    _fmt(s.get("forced_final_rate")),
                    _fmt(s.get("format_valid_rate")),
                    _fmt(s.get("mean_rounds"), 2),
                    _fmt(s.get("mean_total_tokens"), 0),
                    _fmt(s.get("success_per_1k_tokens"), 4),
                    _fmt(s.get("evidence_recall")),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Condition aggregates (pooled over methods)")
    lines.append("")
    lines.append(
        "| Condition | Evidence available | n | Accuracy | Overtrust | Undertrust | Evidence recall "
        "| Evidence completeness | Mean rounds | Mean tokens |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for condition in conditions:
        s = report["by_condition"].get(condition) or {}
        meta = next((c for c in report.get("conditions", []) if c["name"] == condition), {})
        lines.append(
            "| "
            + " | ".join(
                [
                    condition,
                    str(meta.get("evidence_available")),
                    str(s.get("n")),
                    _fmt(s.get("correct_rate")),
                    _fmt(s.get("overtrust_rate")),
                    _fmt(s.get("undertrust_rate")),
                    _fmt(s.get("evidence_recall")),
                    _fmt(s.get("evidence_completeness")),
                    _fmt(s.get("mean_rounds"), 2),
                    _fmt(s.get("mean_total_tokens"), 0),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## All 35 configurations")
    lines.append("")
    lines.append(
        "| Config | n | Accuracy | Format valid | Overtrust | Undertrust | Forced final | Mean rounds "
        "| Tool calls | Mean tokens | Cost USD |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for config_id, s in report["cells"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    config_id,
                    str(s.get("n")),
                    _fmt(s.get("correct_rate")),
                    _fmt(s.get("format_valid_rate")),
                    _fmt(s.get("overtrust_rate")),
                    _fmt(s.get("undertrust_rate")),
                    _fmt(s.get("forced_final_rate")),
                    _fmt(s.get("mean_rounds"), 2),
                    _fmt(s.get("mean_tool_calls"), 2),
                    _fmt(s.get("mean_total_tokens"), 0),
                    _fmt(s.get("total_cost_usd"), 4),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Definitions")
    lines.append("")
    for key, value in report.get("definitions", {}).items():
        lines.append(f"- **{key}**: {value}")
    lines.append("")
    return "\n".join(lines)


def eval_episodes_content_hash_from_cells(episodes_dir: str | Path, cells: list[dict[str, Any]]) -> str:
    """Deterministic hash over episode records for the given cell list."""
    cell_dir = Path(episodes_dir)
    records: list[dict[str, Any]] = []
    for cell in cells:
        for episode in iter_cell_episodes(cell_dir, cell["config_id"]):
            cleaned = {k: v for k, v in episode.items() if k not in {"generated_at", "error"}}
            records.append(cleaned)
    records.sort(key=lambda r: (r["config_id"], r["root_uid"]))
    text = "\n".join(canonical_json(r) for r in records)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def eval_episodes_content_hash(out_dir: str | Path) -> str:
    """Deterministic hash over all episode records, independent of wall-clock fields."""
    out = Path(out_dir)
    manifest = json.loads((out / "eval_manifest.json").read_text(encoding="utf-8"))
    return eval_episodes_content_hash_from_cells(out / "episodes", manifest["cells"])
