"""Streaming, sharded, idempotent export of verified pairs, traces, and trees.

The database is the source of truth.  A read-only WAL connection reads one
root at a time (bounded memory) and streams JSON records to shard files whose
names depend only on root_uid.  All files plus an export manifest are built in
a temporary directory and swapped into place atomically.

Datasets:
  * sft_pairs  - one verified question->answer SFT unit (target KPI n_pairs);
  * sft_traces - one full root->terminal-leaf selected dialogue path;
  * trees      - per-root audit tree (nodes with baselines/candidates/stop
                 reasons, pair IDs, trace IDs, aggregate stats).
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .state import AgentState
from .utils import canonical_json, sha256_json, sha256_text, stable_int, utc_now

EXPORT_SCHEMA_VERSION = 1


@contextmanager
def open_readonly(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    path = Path(db_path).resolve()
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _json_line(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"


class _ShardWriter:
    """Lazily opened hashed JSONL writers keyed by dataset and shard index."""

    def __init__(self, directory: Path, dataset: str, shard_count: int):
        self.directory = directory
        self.dataset = dataset
        self.shard_count = max(1, shard_count)
        self._handles: dict[int, Any] = {}
        self.counts: dict[int, int] = {}

    def filename(self, shard: int) -> str:
        if self.shard_count == 1:
            return f"{self.dataset}.jsonl"
        return f"{self.dataset}-{shard:05d}-of-{self.shard_count:05d}.jsonl"

    def write(self, root_uid: str, record: dict[str, Any]) -> None:
        shard = stable_int(root_uid) % self.shard_count
        handle = self._handles.get(shard)
        if handle is None:
            handle = (self.directory / self.filename(shard)).open("w", encoding="utf-8")
            self._handles[shard] = handle
            self.counts[shard] = 0
        handle.write(_json_line(record))
        self.counts[shard] += 1

    def close(self) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = []
        for shard in sorted(self._handles):
            handle = self._handles[shard]
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            path = self.directory / self.filename(shard)
            files.append(
                {
                    "name": path.name,
                    "shard": shard,
                    "rows": int(self.counts.get(shard, 0)),
                    "sha256": _file_sha256(path),
                }
            )
        self._handles.clear()
        return files


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decode_node_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["result"] = json.loads(item.pop("result_json"))
    return item


def _decode_pair_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["metrics"] = json.loads(item.pop("metrics_json"))
    item["record"] = json.loads(item.pop("record_json"))
    return item


def _aggregate_stats(nodes: list[dict[str, Any]]) -> dict[str, Any]:
    total: dict[str, Any] = {
        "nodes_total": len(nodes),
        "nodes_expanded": 0,
        "nodes_baselined": 0,
        "branches_pruned": 0,
        "solver_samples_used": 0,
        "screening_samples_used": 0,
        "candidates_evaluated": 0,
        "candidate_passed": 0,
        "candidate_selected": 0,
        "candidate_dedup_dropped": 0,
        "communication_tokens_generated": 0,
        "communication_tokens_selected": 0,
        "cache_hits": 0,
        "live_calls": 0,
        "tool_cache_hits": 0,
        "tool_cache_misses": 0,
        "low_baseline_nodes": 0,
    }
    for node in nodes:
        result = node["result"]
        stats = result.get("stats") or {}
        if stats.get("expanded"):
            total["nodes_expanded"] += 1
        if result.get("baseline") is not None:
            total["nodes_baselined"] += 1
        if stats.get("low_baseline"):
            total["low_baseline_nodes"] += 1
        for key in (
            "branches_pruned",
            "solver_samples_used",
            "screening_samples_used",
            "candidates_evaluated",
            "candidate_passed",
            "candidate_selected",
            "candidate_dedup_dropped",
            "communication_tokens_generated",
            "communication_tokens_selected",
            "cache_hits",
            "live_calls",
            "tool_cache_hits",
            "tool_cache_misses",
        ):
            total[key] += int(stats.get(key, 0) or 0)
    return total


def _build_trace_records(
    *,
    root: dict[str, Any],
    root_node_id: str | None,
    pairs: list[dict[str, Any]],
    versions: dict[str, Any],
    run_id: str,
) -> list[dict[str, Any]]:
    """Enumerate selected root->terminal-leaf paths for one root."""
    children: dict[str, list[dict[str, Any]]] = {}
    for pair in pairs:
        children.setdefault(pair["node_id"], []).append(pair)
    for kids in children.values():
        kids.sort(key=lambda p: int(p["selection_order"]))
    if not pairs:
        return []
    # root node is the unique node at depth 1 without a parent
    roots_at_depth_1 = {p["node_id"] for p in pairs if int(p["depth"]) == 1}
    start_node = root_node_id if root_node_id in roots_at_depth_1 else next(iter(roots_at_depth_1))
    root_record = pairs[0]["record"]
    root_public_state = root_record.get("state_pre") or {"task": root["query"], "dialog": []}
    traces: list[dict[str, Any]] = []

    def emit(path: list[dict[str, Any]]) -> None:
        pair_ids = [p["pair_id"] for p in path]
        trace_id = sha256_json(["trace-v1", root["root_uid"], pair_ids])[:32]
        # Verify state-hash chain and rebuild final state.
        state = AgentState(query=root["query"])
        turns = []
        for index, pair in enumerate(path):
            rec = pair["record"]
            if rec["state_pre_hash"] != state.state_hash():
                raise RuntimeError(
                    f"trace state chain mismatch in root {root['root_uid']} pair {pair['pair_id']}"
                )
            state = state.extend(rec["question"], rec["answer"])
            if state.state_hash() != rec["state_post_hash"]:
                raise RuntimeError(f"trace post-state mismatch for pair {pair['pair_id']}")
            turns.append(
                {
                    "pair_id": pair["pair_id"],
                    "node_id": pair["node_id"],
                    "child_node_id": pair["child_node_id"],
                    "depth": pair["depth"],
                    "candidate_idx": pair["candidate_idx"],
                    "question": rec["question"],
                    "answer": rec["answer"],
                    "delta_I": rec["delta_I"],
                    "p_post": rec["post"]["p_post"],
                    "n_post": rec["post"]["n_post"],
                    "tokens": rec["tokens"]["total"],
                    "baseline": rec["baseline"],
                }
            )
        traces.append(
            {
                "trace_id": trace_id,
                "run_id": run_id,
                "root_uid": root["root_uid"],
                "origin_root_id": root.get("origin_root_id"),
                "provider": root.get("provider"),
                "split": root.get("split", "train"),
                "lineage": root.get("lineage", []),
                "root_query": root["query"],
                "state_pre": root_public_state,
                "state_hash_root": AgentState(query=root["query"]).state_hash(),
                "final_state_hash": state.state_hash(),
                "terminal_node_id": path[-1]["child_node_id"],
                "depth_edges": len(path),
                "depth_terminal": len(path) + 1,
                "pair_ids": pair_ids,
                "turns": turns,
                "communication_tokens": int(sum(t["tokens"] for t in turns)),
                "versions": versions,
            }
        )

    def dfs(node_id: str, path: list[dict[str, Any]]) -> None:
        kids = children.get(node_id, [])
        if not kids:
            if path:
                emit(path)
            return
        for pair in kids:
            dfs(pair["child_node_id"], [*path, pair])

    dfs(start_node, [])
    return traces


def export_run(
    db_path: str | Path,
    out_dir: str | Path,
    *,
    shard_count: int = 1,
) -> dict[str, Any]:
    """Export a labeling DB to an atomic sharded directory and return manifest."""
    db_path = Path(db_path).resolve()
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    shard_count = max(1, int(shard_count))
    tmp_dir = out_dir.parent / f".{out_dir.name}.tmp-{uuid.uuid4().hex[:10]}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    writers = {
        "sft_pairs": _ShardWriter(tmp_dir, "sft_pairs", shard_count),
        "sft_traces": _ShardWriter(tmp_dir, "sft_traces", shard_count),
        "trees": _ShardWriter(tmp_dir, "trees", shard_count),
    }
    counts = {"n_pairs": 0, "n_traces": 0, "n_trees": 0}
    split_info: dict[str, Any] = {}
    try:
        with open_readonly(db_path) as conn:
            meta_row = conn.execute("SELECT value FROM meta WHERE key='run_manifest'").fetchone()
            run_manifest = json.loads(meta_row["value"]) if meta_row else {}
            run_id = run_manifest.get("run_id", "unknown")
            versions = {
                "run_id": run_id,
                "config_hash": run_manifest.get("config_hash"),
                "seed": (run_manifest.get("config") or {}).get("run", {}).get("seed"),
                "models": run_manifest.get("model_versions"),
                "prompt_versions": run_manifest.get("prompt_versions"),
                "scorer_version": run_manifest.get("scorer_version"),
                "tokenizer": run_manifest.get("tokenizer_identity"),
            }
            split_manifest = run_manifest.get("split_manifest") or {}
            split_info = {
                "roots_total": split_manifest.get("roots_total"),
                "train_count": split_manifest.get("train_count"),
                "eval_count": split_manifest.get("eval_count"),
                "train_hash": split_manifest.get("train_hash"),
                "eval_hash": split_manifest.get("eval_hash"),
                "train_eval_intersection_size": 0,
            }
            roots = conn.execute(
                "SELECT * FROM roots WHERE split='train' ORDER BY root_uid"
            ).fetchall()
            for root_row in roots:
                root = dict(root_row)
                root["lineage"] = json.loads(root.pop("lineage_json") or "[]")
                root_uid = root["root_uid"]
                node_rows = conn.execute(
                    "SELECT * FROM nodes WHERE root_uid=? ORDER BY depth, node_id",
                    (root_uid,),
                ).fetchall()
                pair_rows = conn.execute(
                    "SELECT * FROM pairs WHERE root_uid=? ORDER BY depth, node_id, selection_order",
                    (root_uid,),
                ).fetchall()
                nodes = [_decode_node_row(r) for r in node_rows]
                pairs = [_decode_pair_row(r) for r in pair_rows]
                if not nodes and not pairs:
                    continue
                # Defensive split guard: export only train roots.
                if root.get("split") != "train":
                    raise RuntimeError(f"non-train root reached export: {root_uid!r}")
                pair_ids = [p["pair_id"] for p in pairs]
                for pair in pairs:
                    writers["sft_pairs"].write(root_uid, pair["record"])
                    counts["n_pairs"] += 1
                root_node_id = None
                for node in nodes:
                    if node.get("parent_node_id") is None and int(node["depth"]) == 1:
                        root_node_id = node["node_id"]
                        break
                traces = _build_trace_records(
                    root=root,
                    root_node_id=root_node_id,
                    pairs=pairs,
                    versions=versions,
                    run_id=run_id,
                )
                trace_ids = []
                for trace in traces:
                    writers["sft_traces"].write(root_uid, trace)
                    trace_ids.append(trace["trace_id"])
                    counts["n_traces"] += 1
                node_versions = (
                    nodes[0]["result"].get("versions") if nodes else versions
                ) or versions
                tree_record = {
                    "record_type": "tree",
                    "run_id": run_id,
                    "root_uid": root_uid,
                    "origin_root_id": root.get("origin_root_id"),
                    "provider": root.get("provider"),
                    "query": root["query"],
                    "split": root.get("split", "train"),
                    "lineage": root.get("lineage", []),
                    "root_status": root.get("status"),
                    "root_attempts": root.get("attempts"),
                    "nodes": [n["result"] for n in nodes],
                    "pair_ids": pair_ids,
                    "sft_pairs": pair_ids,
                    "sft_traces": trace_ids,
                    "n_pairs": len(pair_ids),
                    "n_traces": len(trace_ids),
                    "stats": _aggregate_stats(nodes),
                    "versions": node_versions,
                }
                writers["trees"].write(root_uid, tree_record)
                counts["n_trees"] += 1

        dataset_manifest: dict[str, Any] = {}
        for name, writer in writers.items():
            files = writer.close()
            dataset_manifest[name] = {
                "rows": int(sum(f["rows"] for f in files)),
                "files": files,
            }
        manifest = {
            "schema_version": EXPORT_SCHEMA_VERSION,
            "exported_at": utc_now(),
            "run_id": run_id,
            "shard_count": shard_count,
            "counts": counts,
            "datasets": dataset_manifest,
            "split": split_info,
            "versions": versions,
            "notes": {
                "n_pairs": "verified question->answer SFT units (target KPI)",
                "n_traces": "full root->terminal-leaf selected dialogue paths",
                "trees": "per-root audit records with nodes, pair IDs and trace IDs",
            },
        }
        (tmp_dir / "export_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        # Atomic swap of the export directory.
        backup = out_dir.parent / f".{out_dir.name}.old-{uuid.uuid4().hex[:10]}"
        if out_dir.exists():
            os.replace(out_dir, backup)
        os.replace(tmp_dir, out_dir)
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        return manifest
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def iter_shard_records(export_dir: str | Path, dataset: str) -> Iterator[dict[str, Any]]:
    """Stream records of one exported dataset via its manifest (any shards)."""
    directory = Path(export_dir)
    manifest = json.loads((directory / "export_manifest.json").read_text(encoding="utf-8"))
    entry = manifest["datasets"][dataset]
    for item in entry["files"]:
        with (directory / item["name"]).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)


def load_export_manifest(export_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(export_dir) / "export_manifest.json").read_text(encoding="utf-8"))


_VOLATILE_KEYS = {"created_at", "exported_at", "generated_at", "root_attempts"}


def _strip_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_volatile(item)
            for key, item in value.items()
            if key not in _VOLATILE_KEYS
        }
    if isinstance(value, list):
        return [_strip_volatile(item) for item in value]
    return value


def export_content_hash(export_dir: str | Path, dataset: str) -> str:
    """Deterministic content hash of a dataset independent of shard layout.

    Wall-clock fields (`created_at`, `exported_at`, `generated_at`) and the
    number of claim attempts (`root_attempts`, which naturally increments on a
    kill/resume) are excluded, so a clean run and a resumed run over the same
    deterministic model produce identical pair/trace content hashes.
    """
    directory = Path(export_dir)
    records = list(iter_shard_records(directory, dataset))
    id_key = {
        "sft_pairs": "pair_id",
        "sft_traces": "trace_id",
        "trees": "root_uid",
    }.get(dataset, "pair_id")
    records.sort(key=lambda r: r.get(id_key) or r.get("pair_id") or r.get("trace_id") or r.get("root_uid") or "")
    cleaned = [_strip_volatile(record) for record in records]
    return sha256_text("\n".join(canonical_json(r) for r in cleaned))
