"""Run report: target KPI, trace count, cost, yield, pass-rate by depth."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .export import open_readonly
from .utils import sha256_json


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def build_report(
    db_path: str | Path,
    *,
    export_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with open_readonly(db_path) as conn:
        meta_rows = conn.execute("SELECT key, value FROM meta").fetchall()
        meta: dict[str, Any] = {}
        for row in meta_rows:
            raw_value = row["value"]
            try:
                meta[row["key"]] = json.loads(raw_value)
            except (TypeError, json.JSONDecodeError):
                # Legacy/plain-text meta rows (e.g. created_at) are kept as-is.
                meta[row["key"]] = raw_value
        run_manifest = meta.get("run_manifest", {})
        config = run_manifest.get("config", {})
        run_cfg = config.get("run", {})
        sampling_cfg = config.get("sampling", {})
        target_pairs = int(run_cfg.get("target_pairs", 10_000))

        root_rows = conn.execute(
            "SELECT status, COUNT(*) AS c, SUM(attempts) AS attempts FROM roots GROUP BY status"
        ).fetchall()
        root_status = {str(r["status"]): int(r["c"]) for r in root_rows}
        roots_registered = int(sum(root_status.values()))
        roots_attempted = int(
            conn.execute(
                "SELECT COUNT(*) AS c FROM roots WHERE attempts > 0 OR status IN ('done','dead','running')"
            ).fetchone()["c"]
        )
        roots_done = int(root_status.get("done", 0))
        roots_dead = int(root_status.get("dead", 0))
        roots_running = int(root_status.get("running", 0))
        roots_queued = int(root_status.get("queued", 0))
        non_train_roots_in_db = int(
            conn.execute("SELECT COUNT(*) AS c FROM roots WHERE split != 'train'").fetchone()["c"]
        )
        non_train_pairs = int(
            conn.execute(
                "SELECT COUNT(*) AS c FROM pairs p JOIN roots r ON r.root_uid=p.root_uid WHERE r.split != 'train'"
            ).fetchone()["c"]
        )
        db_pair_count = int(
            conn.execute(
                "SELECT COUNT(*) AS c FROM pairs p JOIN roots r ON r.root_uid=p.root_uid WHERE r.split='train'"
            ).fetchone()["c"]
        )

        node_rows = conn.execute(
            """
            SELECT n.root_uid AS root_uid, n.depth AS depth, n.stop_reason AS stop_reason,
                   n.result_json AS result_json
            FROM nodes n JOIN roots r ON r.root_uid=n.root_uid
            WHERE r.split='train'
            ORDER BY n.root_uid, n.depth
            """
        ).fetchall()

        depth_stats: dict[int, dict[str, Any]] = defaultdict(
            lambda: {
                "nodes": 0,
                "nodes_expanded": 0,
                "nodes_baselined": 0,
                "nodes_with_selected": 0,
                "candidates_evaluated": 0,
                "candidates_passed": 0,
                "candidate_selected": 0,
                "pairs": 0,
                "branches_pruned": 0,
                "dedup_dropped": 0,
                "solver_samples": 0,
                "communication_tokens_generated": 0,
                "communication_tokens_selected": 0,
                "stop_reasons": Counter(),
                "m_values": [],
            }
        )
        stop_reason_counts: Counter[str] = Counter()
        stop_reason_by_depth: dict[str, dict[str, int]] = defaultdict(dict)
        nodes_total = 0
        nodes_expanded = 0
        nodes_baselined = 0
        low_baseline_nodes = 0
        branches_pruned = 0
        dedup_dropped = 0
        quota_limited_nodes = 0
        screening_samples = 0
        solver_samples_nodes = 0
        comm_generated = 0
        comm_selected = 0
        cache_hits = 0
        live_calls = 0
        tool_cache_hits = 0
        tool_cache_misses = 0
        candidates_evaluated_total = 0
        candidates_passed_total = 0
        selected_candidates_total = 0

        for row in node_rows:
            result = json.loads(row["result_json"])
            stats = result.get("stats") or {}
            depth = int(row["depth"])
            stop_reason = str(row["stop_reason"] or result.get("stop_reason") or "unknown")
            nodes_total += 1
            d = depth_stats[depth]
            d["nodes"] += 1
            d["stop_reasons"][stop_reason] += 1
            stop_reason_counts[stop_reason] += 1
            stop_reason_by_depth[str(depth)][stop_reason] = (
                stop_reason_by_depth[str(depth)].get(stop_reason, 0) + 1
            )
            expanded = bool(stats.get("expanded"))
            baselined = result.get("baseline") is not None
            if expanded:
                nodes_expanded += 1
                d["nodes_expanded"] += 1
                d["m_values"].append(int(result.get("M", 0)))
            if baselined:
                nodes_baselined += 1
                d["nodes_baselined"] += 1
            if stats.get("low_baseline"):
                low_baseline_nodes += 1
            if stats.get("quota_limited"):
                quota_limited_nodes += 1
            cand_eval = int(stats.get("candidates_evaluated", 0) or 0)
            cand_pass = int(stats.get("candidate_passed", 0) or 0)
            cand_sel = int(stats.get("candidate_selected", result.get("M", 0)) or 0)
            mirror = int(result.get("M", 0) or 0)
            pairs_here = int(len(result.get("sft_pairs") or []))
            d["candidates_evaluated"] += cand_eval
            d["candidates_passed"] += cand_pass
            d["candidate_selected"] += cand_sel
            d["pairs"] += pairs_here
            if pairs_here:
                d["nodes_with_selected"] += 1
            d["branches_pruned"] += int(stats.get("branches_pruned", 0) or 0)
            d["dedup_dropped"] += int(stats.get("candidate_dedup_dropped", 0) or 0)
            d["solver_samples"] += int(stats.get("solver_samples_used", 0) or 0)
            d["communication_tokens_generated"] += int(
                stats.get("communication_tokens_generated", 0) or 0
            )
            d["communication_tokens_selected"] += int(
                stats.get("communication_tokens_selected", 0) or 0
            )
            candidates_evaluated_total += cand_eval
            candidates_passed_total += cand_pass
            selected_candidates_total += cand_sel
            branches_pruned += int(stats.get("branches_pruned", 0) or 0)
            dedup_dropped += int(stats.get("candidate_dedup_dropped", 0) or 0)
            screening_samples += int(stats.get("screening_samples_used", 0) or 0)
            solver_samples_nodes += int(stats.get("solver_samples_used", 0) or 0)
            comm_generated += int(stats.get("communication_tokens_generated", 0) or 0)
            comm_selected += int(stats.get("communication_tokens_selected", 0) or 0)
            cache_hits += int(stats.get("cache_hits", 0) or 0)
            live_calls += int(stats.get("live_calls", 0) or 0)
            tool_cache_hits += int(stats.get("tool_cache_hits", 0) or 0)
            tool_cache_misses += int(stats.get("tool_cache_misses", 0) or 0)
            if mirror != pairs_here:
                raise RuntimeError(
                    f"node {result.get('node_id')} has M={mirror} but {pairs_here} sft_pairs"
                )

        pass_rate_by_depth: dict[str, dict[str, Any]] = {}
        pairs_by_depth: dict[str, int] = {}
        for depth in sorted(depth_stats):
            d = depth_stats[depth]
            evaluated = int(d["candidates_evaluated"])
            passed = int(d["candidates_passed"])
            selected = int(d["candidate_selected"])
            pass_rate_by_depth[str(depth)] = {
                "nodes": d["nodes"],
                "nodes_expanded": d["nodes_expanded"],
                "nodes_baselined": d["nodes_baselined"],
                "nodes_with_selected": d["nodes_with_selected"],
                "candidates_evaluated": evaluated,
                "candidates_passed": passed,
                "candidates_selected": selected,
                "pass_rate": (passed / evaluated) if evaluated else None,
                "selection_rate": (selected / evaluated) if evaluated else None,
                "mean_selected_M": _mean([float(v) for v in d["m_values"]]),
                "pairs": int(d["pairs"]),
                "branches_pruned": int(d["branches_pruned"]),
                "dedup_dropped": int(d["dedup_dropped"]),
                "solver_samples": int(d["solver_samples"]),
                "stop_reasons": dict(sorted(d["stop_reasons"].items())),
            }
            pairs_by_depth[str(depth)] = int(d["pairs"])

        budget_row = conn.execute(
            """
            SELECT COALESCE(SUM(CASE WHEN status='committed' THEN actual ELSE 0 END), 0) AS used,
                   COALESCE(SUM(CASE WHEN status='pending' THEN amount ELSE 0 END), 0) AS pending
            FROM budget_reservations
            """
        ).fetchone()
        samples_used = int(budget_row["used"])
        samples_pending = int(budget_row["pending"])

        usage_row = conn.execute(
            """
            SELECT COALESCE(SUM(prompt_tokens),0) AS pin,
                   COALESCE(SUM(completion_tokens),0) AS pout,
                   COALESCE(SUM(cost_usd),0) AS usd,
                   COUNT(*) AS calls,
                   COALESCE(AVG(latency_ms),0) AS avg_latency
            FROM model_calls
            """
        ).fetchone()
        usage = {
            "input_tokens": int(usage_row["pin"]),
            "output_tokens": int(usage_row["pout"]),
            "total_tokens": int(usage_row["pin"]) + int(usage_row["pout"]),
            "cost_usd": float(usage_row["usd"]),
            "model_calls": int(usage_row["calls"]),
            "avg_latency_ms": float(usage_row["avg_latency"]),
        }
        role_rows = conn.execute(
            """
            SELECT role, COUNT(*) AS calls, COALESCE(SUM(prompt_tokens),0) AS pin,
                   COALESCE(SUM(completion_tokens),0) AS pout, COALESCE(SUM(cost_usd),0) AS usd
            FROM model_calls GROUP BY role
            """
        ).fetchall()
        usage_by_role = {
            str(r["role"]): {
                "calls": int(r["calls"]),
                "input_tokens": int(r["pin"]),
                "output_tokens": int(r["pout"]),
                "cost_usd": float(r["usd"]),
            }
            for r in role_rows
        }
        cache_entries = int(conn.execute("SELECT COUNT(*) AS c FROM llm_cache").fetchone()["c"])
        tool_cache_entries = int(conn.execute("SELECT COUNT(*) AS c FROM tool_cache").fetchone()["c"])
        dead_letters = int(
            conn.execute("SELECT COUNT(*) AS c FROM dead_letters WHERE resolved=0").fetchone()["c"]
        )

        manifest_counts = (export_manifest or {}).get("counts") or {}
        n_pairs = int(manifest_counts.get("n_pairs", db_pair_count))
        n_traces = int(manifest_counts["n_traces"]) if "n_traces" in manifest_counts else None
        n_trees = int(manifest_counts["n_trees"]) if "n_trees" in manifest_counts else None
        if export_manifest is not None and n_pairs != db_pair_count:
            raise RuntimeError(
                f"export manifest n_pairs={n_pairs} != database train pairs={db_pair_count}"
            )

        split_manifest = run_manifest.get("split_manifest") or {}
        train_ids = set(split_manifest.get("train_root_uids") or [])
        eval_ids = set(split_manifest.get("eval_root_uids") or [])
        intersection = sorted(train_ids & eval_ids)

        total_cost = usage["cost_usd"]
        cost_per_pair = (total_cost / n_pairs) if n_pairs > 0 else None
        yield_per_root = (n_pairs / roots_attempted) if roots_attempted > 0 else None
        yield_per_done_root = (n_pairs / roots_done) if roots_done > 0 else None
        target_met = n_pairs >= target_pairs
        started = _parse_ts(meta.get("run_started_at"))
        finished = _parse_ts(meta.get("run_finished_at"))
        elapsed = (
            max(0.0, (finished - started).total_seconds())
            if started is not None and finished is not None
            else None
        )
        pairs_per_hour = (n_pairs / (elapsed / 3600.0)) if elapsed and elapsed > 0 else None
        total_lookups = cache_hits + live_calls
        generation_roles = ("orchestrator", "subagent")
        gen_usage = {
            "calls": sum(usage_by_role.get(r, {}).get("calls", 0) for r in generation_roles),
            "input_tokens": sum(
                usage_by_role.get(r, {}).get("input_tokens", 0) for r in generation_roles
            ),
            "output_tokens": sum(
                usage_by_role.get(r, {}).get("output_tokens", 0) for r in generation_roles
            ),
            "cost_usd": sum(usage_by_role.get(r, {}).get("cost_usd", 0.0) for r in generation_roles),
        }
        solver_usage = usage_by_role.get(
            "solver", {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        )
        screening_usage = usage_by_role.get(
            "screening", {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        )
        judge_usage = usage_by_role.get(
            "judge", {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        )

        report = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run": {
                "run_id": run_manifest.get("run_id"),
                "name": run_cfg.get("name"),
                "config_hash": run_manifest.get("config_hash"),
                "seed": run_cfg.get("seed"),
                "gate_mode": sampling_cfg.get("gate_mode"),
                "K": sampling_cfg.get("K"),
                "N": sampling_cfg.get("N"),
                "M_max": sampling_cfg.get("M_max"),
                "D_max": sampling_cfg.get("D_max"),
                "B": sampling_cfg.get("B"),
                "stopped_with_reason": meta.get("run_stop_reason"),
            },
            "n_pairs": n_pairs,
            "n_traces": n_traces,
            "n_trees": n_trees,
            "db_train_pairs": db_pair_count,
            "target": {
                "target_pairs": target_pairs,
                "n_pairs": n_pairs,
                "met": target_met,
                "status": "TARGET_MET" if target_met else "TARGET_NOT_MET",
                "deficit_pairs": max(0, target_pairs - n_pairs),
            },
            "cost_per_pair_usd": cost_per_pair,
            "yield_per_root": yield_per_root,
            "yield_per_done_root": yield_per_done_root,
            "pass_rate_by_depth": pass_rate_by_depth,
            "pairs_by_depth": pairs_by_depth,
            "roots": {
                "registered": roots_registered,
                "attempted": roots_attempted,
                "done": roots_done,
                "dead": roots_dead,
                "running": roots_running,
                "queued": roots_queued,
                "status_counts": root_status,
            },
            "nodes": {
                "total": nodes_total,
                "expanded": nodes_expanded,
                "baselined": nodes_baselined,
                "low_baseline_nodes": low_baseline_nodes,
                "branches_pruned": branches_pruned,
                "quota_limited_nodes": quota_limited_nodes,
                "stop_reason_counts": dict(sorted(stop_reason_counts.items())),
                "stop_reasons_by_depth": dict(sorted(stop_reason_by_depth.items())),
            },
            "candidates": {
                "evaluated": candidates_evaluated_total,
                "passed_gates": candidates_passed_total,
                "selected": selected_candidates_total,
                "dedup_dropped": dedup_dropped,
                "pass_rate": (
                    candidates_passed_total / candidates_evaluated_total
                    if candidates_evaluated_total
                    else None
                ),
            },
            "samples": {
                "solver_samples_used": samples_used,
                "solver_samples_pending": samples_pending,
                "solver_samples_nodes_sum": solver_samples_nodes,
                "screening_samples_used": screening_samples,
                "max_solver_samples": run_cfg.get("max_solver_samples"),
                "B_per_root": sampling_cfg.get("B"),
            },
            "usage": usage,
            "usage_by_role": usage_by_role,
            "labeling_cost": {
                "total_usd": total_cost,
                "solver_usd": float(solver_usage.get("cost_usd", 0.0)),
                "generation_usd": float(gen_usage["cost_usd"]),
                "screening_usd": float(screening_usage.get("cost_usd", 0.0)),
                "judge_usd": float(judge_usage.get("cost_usd", 0.0)),
                "solver_calls": int(solver_usage.get("calls", 0)),
                "solver_input_tokens": int(solver_usage.get("input_tokens", 0)),
                "solver_output_tokens": int(solver_usage.get("output_tokens", 0)),
                "judge_calls": int(judge_usage.get("calls", 0)),
                "judge_input_tokens": int(judge_usage.get("input_tokens", 0)),
                "judge_output_tokens": int(judge_usage.get("output_tokens", 0)),
                "judge_tokens": int(judge_usage.get("input_tokens", 0))
                + int(judge_usage.get("output_tokens", 0)),
                "judge_usd": float(judge_usage.get("cost_usd", 0.0)),
                "cost_per_pair_usd": cost_per_pair,
            },
            "communication_overhead": {
                "selected_question_answer_tokens": comm_selected,
                "generated_candidate_question_answer_tokens": comm_generated,
                "selected_tokens_per_pair": (comm_selected / n_pairs) if n_pairs else None,
                "orchestrator_calls": int(usage_by_role.get("orchestrator", {}).get("calls", 0)),
                "subagent_calls": int(usage_by_role.get("subagent", {}).get("calls", 0)),
                "generation_input_tokens": int(gen_usage["input_tokens"]),
                "generation_output_tokens": int(gen_usage["output_tokens"]),
                "generation_cost_usd": float(gen_usage["cost_usd"]),
                "tool_cache_hits": tool_cache_hits,
                "tool_cache_misses": tool_cache_misses,
                "note": (
                    "Question+answer tokens only for the communication metric; solver and "
                    "tool-call tokens excluded there. All live LLM calls are costed under "
                    "labeling_cost/usage."
                ),
            },
            "cache": {
                "llm_cache_entries": cache_entries,
                "tool_cache_entries": tool_cache_entries,
                "node_cache_hits": cache_hits,
                "node_live_calls": live_calls,
                "cache_hit_rate": (cache_hits / total_lookups) if total_lookups else None,
            },
            "runtime": {
                "started_at": meta.get("run_started_at"),
                "finished_at": meta.get("run_finished_at"),
                "elapsed_seconds": elapsed,
                "pairs_per_hour": pairs_per_hour,
            },
            "budget": {
                "samples_used": samples_used,
                "samples_pending": samples_pending,
                "max_solver_samples": run_cfg.get("max_solver_samples"),
                "max_labeling_usd": run_cfg.get("max_labeling_usd"),
                "max_labeling_tokens": run_cfg.get("max_labeling_tokens"),
                "actual_cost_usd": total_cost,
                "actual_tokens": usage["total_tokens"],
            },
            "split": {
                "roots_total": split_manifest.get("roots_total"),
                "train_count": split_manifest.get("train_count"),
                "eval_count": split_manifest.get("eval_count"),
                "train_hash": split_manifest.get("train_hash"),
                "eval_hash": split_manifest.get("eval_hash"),
                "train_eval_intersection_size": len(intersection),
                "train_eval_intersection_empty": len(intersection) == 0,
                "non_train_roots_in_labeling_db": non_train_roots_in_db,
                "non_train_pairs_in_db": non_train_pairs,
                "split_salt": split_manifest.get("salt"),
            },
            "dead_letters": dead_letters,
            "versions": {
                "config_hash": run_manifest.get("config_hash"),
                "seed": run_cfg.get("seed"),
                "model_versions": run_manifest.get("model_versions"),
                "prompt_versions": run_manifest.get("prompt_versions"),
                "scorer_version": run_manifest.get("scorer_version"),
                "tokenizer_identity": run_manifest.get("tokenizer_identity"),
                "corpus_version": run_manifest.get("corpus_version"),
            },
            "projection": meta.get("projection"),
            "definitions": {
                "n_pairs": "unique verified question->answer pairs exported after gates, dedup, quota",
                "n_traces": "full root->terminal-leaf selected dialogue paths (separate from n_pairs)",
                "cost_per_pair_usd": "all live LLM cost (solver + candidate generation + judge) / n_pairs",
                "yield_per_root": "n_pairs / train roots attempted (attempts > 0 or done/dead/running)",
                "pass_rate_by_depth": "candidates passing hard gates / candidates evaluated at that depth",
                "branches_pruned": "baseline-evaluated nodes ending with zero selected pairs (saturation, no_feasible_post, none_passed, all_deduped, quota, screened_out)",
            },
        }
        # Fail loudly if the split invariant was violated.
        if intersection or non_train_roots_in_db or non_train_pairs:
            report["target"]["status"] = "SPLIT_VIOLATION"
        return report


def render_report_markdown(report: dict[str, Any]) -> str:
    t = report["target"]
    lines = [
        f"# Labeling report — {report['run'].get('name')}",
        "",
        f"- **Target KPI `n_pairs`:** {report['n_pairs']:,} / {t['target_pairs']:,} — **{t['status']}**",
        f"- **`n_traces` (full root→leaf paths):** {report['n_traces']}",
        f"- **Roots attempted / done / dead:** {report['roots']['attempted']} / {report['roots']['done']} / {report['roots']['dead']}",
        f"- **Yield per attempted root:** {report['yield_per_root']}",
        f"- **Cost per pair (USD):** {report['cost_per_pair_usd']}",
        f"- **Total labeling cost (USD):** {report['labeling_cost']['total_usd']:.6f}",
        f"- **Solver samples used:** {report['samples']['solver_samples_used']:,} (pending {report['samples']['solver_samples_pending']})",
        f"- **Nodes expanded / total:** {report['nodes']['expanded']} / {report['nodes']['total']}",
        f"- **Branches pruned:** {report['nodes']['branches_pruned']}",
        f"- **Candidate pass rate:** {report['candidates']['pass_rate']}",
        f"- **Cache hit rate (node lookups):** {report['cache']['cache_hit_rate']}",
        f"- **Pairs/hour:** {report['runtime']['pairs_per_hour']}",
        f"- **Split:** {report['split']['train_count']} train / {report['split']['eval_count']} eval; intersection={report['split']['train_eval_intersection_size']}",
        f"- **Gate mode:** {report['run'].get('gate_mode')}, K={report['run'].get('K')}, N={report['run'].get('N')}, M_max={report['run'].get('M_max')}, D_max={report['run'].get('D_max')}, B={report['run'].get('B')}",
        "",
        "## Pass rate by depth",
        "",
        "| depth | nodes | expanded | baselined | candidates | passed | pass rate | selected | pairs | pruned | mean M | stop reasons |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for depth, d in sorted(report["pass_rate_by_depth"].items(), key=lambda kv: int(kv[0])):
        pr = "—" if d["pass_rate"] is None else f"{d['pass_rate']:.3f}"
        mean_m = "—" if d["mean_selected_M"] is None else f"{d['mean_selected_M']:.2f}"
        reasons = ", ".join(f"{k}:{v}" for k, v in d["stop_reasons"].items())
        lines.append(
            f"| {depth} | {d['nodes']} | {d['nodes_expanded']} | {d['nodes_baselined']} | "
            f"{d['candidates_evaluated']} | {d['candidates_passed']} | {pr} | "
            f"{d['candidates_selected']} | {d['pairs']} | {d['branches_pruned']} | {mean_m} | {reasons} |"
        )
    lines += [
        "",
        "## Stop reasons",
        "",
        "| reason | nodes |",
        "|---|---:|",
    ]
    for reason, count in report["nodes"]["stop_reason_counts"].items():
        lines.append(f"| {reason} | {count} |")
    lines += [
        "",
        "## Cost and communication",
        "",
        f"- solver: calls={report['labeling_cost']['solver_calls']}, input={report['labeling_cost']['solver_input_tokens']}, output={report['labeling_cost']['solver_output_tokens']}, USD={report['labeling_cost']['solver_usd']:.6f}",
        f"- judge: calls={report['labeling_cost']['judge_calls']}, input={report['labeling_cost']['judge_input_tokens']}, output={report['labeling_cost']['judge_output_tokens']}, tokens={report['labeling_cost']['judge_tokens']}, USD={report['labeling_cost']['judge_usd']:.6f}",
        f"- candidate generation: calls={report['communication_overhead']['orchestrator_calls'] + report['communication_overhead']['subagent_calls']}, input={report['communication_overhead']['generation_input_tokens']}, output={report['communication_overhead']['generation_output_tokens']}, USD={report['communication_overhead']['generation_cost_usd']:.6f}",
        f"- communication question+answer tokens: selected={report['communication_overhead']['selected_question_answer_tokens']}, generated={report['communication_overhead']['generated_candidate_question_answer_tokens']}",
        f"- tool cache: hits={report['communication_overhead']['tool_cache_hits']}, misses={report['communication_overhead']['tool_cache_misses']}",
        "",
        "Definitions: n_pairs is the target KPI (verified Q→A pairs); n_traces counts full root→leaf paths and is reported separately.",
        "",
    ]
    return "\n".join(lines)
