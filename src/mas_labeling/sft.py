"""Streaming SFT role-example export from verified labeling pairs.

One verified pair (orchestrator question, packaged subagent answer) yields
two role examples, built from the same role prompts and the same role
documents as the labeling run:

  * orchestrator example: public task, dialogue and the root's evidence-only
    document texts (evidence minus gold) -> assistant target
    ``{"question": ...}``;
  * subagent example: public task, dialogue, orchestrator question, the
    root's gold document texts and the whole negative document texts that
    fit the context window -> assistant target ``{"answer": ...}``.

No tools anywhere: one generation per role from the documents in context.
Metadata never carries gold answers or doc id lists.  The builder is
streaming and atomic, just like the labeling export, so it never holds the
dataset in memory.
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Iterator

from .export import (
    _ShardWriter,
    _file_sha256,
    export_content_hash,
    iter_shard_records,
    load_export_manifest,
)
from .roles import (
    PromptRegistry,
    orchestrator_messages,
    subagent_initial_messages,
)
from .partition import negative_docids, start_documents
from .state import AgentState, Turn
from .tokenizer import SimpleTokenizer, TokenCounter
from .utils import atomic_write_json, canonical_json, sha256_json, sha256_text, utc_now

SFT_SCHEMA_VERSION = 1
DATASET_NAME = "sft_role_examples"
_FORBIDDEN_METADATA_KEYS = {
    "gold",
    "gold_answer",
    "gold_answers",
    "gold_docs",
    "evidence_docs",
    "negative_docs",
    "answers",
}


def state_from_public_dict(public: dict[str, Any]) -> AgentState:
    """Reconstruct the immutable public state from a serialized state_pre."""
    if public.get("schema_version") != 1:
        raise ValueError(f"unsupported state schema_version: {public.get('schema_version')!r}")
    task = public.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("state_pre.task must be a non-empty string")
    turns: list[Turn] = []
    for index, item in enumerate(public.get("dialog") or []):
        if item.get("role") != "orchestrator":
            raise ValueError(f"dialog[{index}] has unexpected role {item.get('role')!r}")
        question = item.get("question")
        answer = item.get("subagent_answer")
        if not isinstance(question, str) or not isinstance(answer, str):
            raise ValueError(f"dialog[{index}] must contain question and subagent_answer strings")
        turns.append(Turn(question=question, answer=answer))
    return AgentState(query=task, turns=tuple(turns))


def _validate_example(example: dict[str, Any]) -> None:
    messages = example.get("messages")
    if not isinstance(messages, list) or len(messages) < 3:
        raise ValueError(f"example {example.get('example_id')}: messages too short")
    if messages[0].get("role") != "system":
        raise ValueError(f"example {example.get('example_id')}: first message must be system")
    if messages[-1].get("role") != "assistant":
        raise ValueError(f"example {example.get('example_id')}: last message must be assistant")
    if sum(1 for m in messages if m.get("role") == "system") != 1:
        raise ValueError(f"example {example.get('example_id')}: expected exactly one system message")
    for index, message in enumerate(messages):
        if message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(f"example {example.get('example_id')}: bad role at {index}")
        if not isinstance(message.get("content"), str) or not message["content"]:
            raise ValueError(f"example {example.get('example_id')}: empty content at {index}")
    meta = example.get("metadata") or {}
    leaked = _FORBIDDEN_METADATA_KEYS & set(meta)
    if leaked:
        raise ValueError(f"example {example.get('example_id')}: forbidden metadata {sorted(leaked)}")


def _assistant_turns(messages: list[dict[str, str]]) -> int:
    return sum(1 for m in messages if m["role"] == "assistant")


def _example_token_counts(
    example_id: str,
    pair_id: str,
    role: str,
    messages: list[dict[str, str]],
    state_hash: str,
    question: str,
    answer: str,
    depth: int,
    candidate_idx: int,
    versions: dict[str, Any],
    tokens: dict[str, Any],
    tokenizer: TokenCounter,
) -> tuple[dict[str, Any], int, int]:
    prompt_tokens = 0
    target_tokens = 0
    for message in messages:
        count = int(tokenizer.count(message["content"]))
        if message["role"] == "assistant":
            target_tokens += count
        else:
            prompt_tokens += count
    example = {
        "schema_version": SFT_SCHEMA_VERSION,
        "example_id": example_id,
        "role": role,
        "messages": messages,
        "metadata": {
            "source": "strict_labeling",
            "pair_id": pair_id,
            "root_uid": None,  # filled by caller
            "role": role,
            "depth": depth,
            "candidate_idx": candidate_idx,
            "state_hash": state_hash,
            "question": question,
            "answer": answer,
            "selection_tokens": dict(tokens),
            "prompt_tokens": prompt_tokens,
            "target_tokens": target_tokens,
            "total_tokens": prompt_tokens + target_tokens,
            "assistant_turns": _assistant_turns(messages),
            "versions": versions,
        },
    }
    return example, prompt_tokens, target_tokens


def _build_pair_examples(
    pair: dict[str, Any],
    prompts: PromptRegistry,
    tokenizer: TokenCounter,
    *,
    partition: dict[str, dict[str, set[str]]] | None = None,
    corpus: Any = None,
    negative_docids_list: list[str] | None = None,
    context_budget_tokens: int = 24000,
) -> list[tuple[dict[str, Any], int, int]]:
    pair_id = str(pair.get("pair_id") or "")
    root_uid = str(pair.get("root_uid") or "")
    if not pair_id or not root_uid:
        raise ValueError("pair record missing pair_id or root_uid")
    if pair.get("split") != "train":
        raise ValueError(f"pair {pair_id}: refusing to build SFT example for split={pair.get('split')!r}")
    if not pair.get("passed"):
        raise ValueError(f"pair {pair_id}: record did not pass hard gates")
    state = state_from_public_dict(pair.get("state_pre") or {})
    if state.state_hash() != pair.get("state_pre_hash"):
        raise ValueError(f"pair {pair_id}: state_pre hash mismatch")
    generation = pair.get("generation") or {}
    question = str(pair.get("question") or generation.get("question") or "")
    answer = str(pair.get("answer") or generation.get("answer") or "")
    if not question.strip():
        raise ValueError(f"pair {pair_id}: orchestrator question must be a non-empty string")
    if not answer.strip():
        raise ValueError(f"pair {pair_id}: verified answer must be a non-empty string")
    depth = int(pair["depth"])
    candidate_idx = int(pair["candidate_idx"])
    versions = pair.get("versions") or {}
    tokens = pair.get("tokens") or {}

    # ---- orchestrator example: public task + dialogue + evidence-only docs
    orch_docs = start_documents(partition, corpus, root_uid, "orchestrator")
    orch_messages = orchestrator_messages(state, prompts, evidence_documents=orch_docs or None)
    import json as _json

    orch_target = _json.dumps({"question": question}, ensure_ascii=False)
    orch_messages = [*orch_messages, {"role": "assistant", "content": orch_target}]
    orch_example, orch_prompt_tokens, orch_target_tokens = _example_token_counts(
        sha256_json(["sft-example-v1", "orchestrator", pair_id]),
        pair_id,
        "orchestrator",
        orch_messages,
        state.state_hash(),
        question,
        answer,
        depth,
        candidate_idx,
        versions,
        tokens,
        tokenizer,
    )
    orch_example["metadata"]["root_uid"] = root_uid

    # ---- subagent example: gold docs + whole negatives up to the window
    gold_docs = start_documents(partition, corpus, root_uid, "subagent")
    sub_messages = subagent_initial_messages(
        state,
        question,
        prompts,
        gold_docs or None,
        negative_docids_list,
        corpus,
        context_budget_tokens,
        tokenizer,
    )
    if sub_messages[-1]["role"] != "user":
        raise ValueError(f"pair {pair_id}: subagent messages do not end with the user question")
    sub_answer_text = json.dumps({"answer": answer}, ensure_ascii=False)
    sub_messages.append({"role": "assistant", "content": sub_answer_text})
    sub_example, sub_prompt_tokens, sub_target_tokens = _example_token_counts(
        sha256_json(["sft-example-v1", "subagent", pair_id]),
        pair_id,
        "subagent",
        sub_messages,
        state.state_hash(),
        question,
        answer,
        depth,
        candidate_idx,
        versions,
        tokens,
        tokenizer,
    )
    sub_example["metadata"]["root_uid"] = root_uid
    _validate_example(orch_example)
    _validate_example(sub_example)
    return [
        (orch_example, orch_prompt_tokens, orch_target_tokens),
        (sub_example, sub_prompt_tokens, sub_target_tokens),
    ]


def build_sft_role_examples(
    export_dir: str | Path,
    out_dir: str | Path,
    *,
    shard_count: int = 1,
    tokenizer: TokenCounter | None = None,
    source_export_manifest: dict[str, Any] | None = None,
    partition: dict[str, dict[str, set[str]]] | None = None,
    corpus: Any = None,
    context_budget_tokens: int = 24000,
) -> dict[str, Any]:
    """Stream exported verified pairs into sharded role-example chat JSONL."""
    export_dir = Path(export_dir)
    out_dir = Path(out_dir)
    if source_export_manifest is None:
        source_export_manifest = load_export_manifest(export_dir)
    split = source_export_manifest.get("split") or {}
    if int(split.get("train_eval_intersection_size", 0) or 0) != 0:
        raise RuntimeError("source export has a non-empty train/eval intersection; refusing")
    if "sft_pairs" not in (source_export_manifest.get("datasets") or {}):
        raise FileNotFoundError(f"export at {export_dir} has no sft_pairs dataset")
    prompts = PromptRegistry.load_default()
    tokenizer = tokenizer or SimpleTokenizer()
    shard_count = max(1, int(shard_count))
    negative_ids = (
        negative_docids(partition, corpus) if partition and corpus is not None else None
    )

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir.parent / f".{out_dir.name}.tmp-{uuid.uuid4().hex[:10]}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    writer = _ShardWriter(tmp_dir, "sft_role_examples", shard_count)
    seen_pair_ids: set[str] = set()
    seen_example_ids: set[str] = set()
    n_pairs = 0
    counts_by_role = {"orchestrator": 0, "subagent": 0}
    assistant_turns = {"orchestrator": 0, "subagent": 0}
    target_tokens = {"orchestrator": 0, "subagent": 0}
    prompt_tokens = {"orchestrator": 0, "subagent": 0}
    max_total_tokens = {"orchestrator": 0, "subagent": 0}
    roots: set[str] = set()
    try:
        for pair in iter_shard_records(export_dir, "sft_pairs"):
            pair_id = str(pair.get("pair_id") or "")
            if not pair_id:
                raise ValueError("exported pair without pair_id")
            if pair_id in seen_pair_ids:
                raise RuntimeError(f"duplicate pair_id in source export: {pair_id}")
            seen_pair_ids.add(pair_id)
            n_pairs += 1
            roots.add(str(pair["root_uid"]))
            for example, prompt_count, target_count in _build_pair_examples(
                pair,
                prompts,
                tokenizer,
                partition=partition,
                corpus=corpus,
                negative_docids_list=negative_ids,
                context_budget_tokens=context_budget_tokens,
            ):
                example_id = example["example_id"]
                if example_id in seen_example_ids:
                    raise RuntimeError(f"duplicate example_id: {example_id}")
                seen_example_ids.add(example_id)
                role = example["role"]
                meta = example["metadata"]
                counts_by_role[role] += 1
                assistant_turns[role] += int(meta["assistant_turns"])
                target_tokens[role] += int(target_count)
                prompt_tokens[role] += int(prompt_count)
                max_total_tokens[role] = max(
                    int(max_total_tokens[role]), int(meta["total_tokens"])
                )
                writer.write(str(meta["root_uid"]), example)
        files = writer.close()
        manifest = {
            "schema_version": SFT_SCHEMA_VERSION,
            "generated_at": utc_now(),
            "source_export": {
                "run_id": source_export_manifest.get("run_id"),
                "counts": source_export_manifest.get("counts"),
                "datasets": source_export_manifest.get("datasets"),
                "versions": source_export_manifest.get("versions"),
                "split": split,
                "content_hashes": {
                    "sft_pairs": export_content_hash(export_dir, "sft_pairs"),
                    "sft_traces": export_content_hash(export_dir, "sft_traces"),
                },
            },
            "tokenizer_identity": tokenizer.identity,
            "shard_count": shard_count,
            "counts": {
                "n_pairs": n_pairs,
                "n_examples": int(sum(counts_by_role.values())),
                "n_roots": len(roots),
                "by_role": counts_by_role,
                "assistant_turns_by_role": assistant_turns,
                "prompt_tokens_by_role": prompt_tokens,
                "target_tokens_by_role": target_tokens,
                "total_tokens": int(sum(prompt_tokens.values()) + sum(target_tokens.values())),
            },
            "efficiency": {
                "by_role": {
                    role: {
                        "examples": int(counts_by_role[role]),
                        "total_tokens": int(prompt_tokens[role] + target_tokens[role]),
                        "mean_prompt_tokens": round(
                            prompt_tokens[role] / counts_by_role[role], 2
                        )
                        if counts_by_role[role]
                        else 0.0,
                        "mean_target_tokens": round(
                            target_tokens[role] / counts_by_role[role], 2
                        )
                        if counts_by_role[role]
                        else 0.0,
                        "mean_total_tokens": round(
                            (prompt_tokens[role] + target_tokens[role])
                            / counts_by_role[role],
                            2,
                        )
                        if counts_by_role[role]
                        else 0.0,
                        "max_total_tokens": max_total_tokens[role],
                        "mean_assistant_turns": round(
                            assistant_turns[role] / counts_by_role[role], 2
                        )
                        if counts_by_role[role]
                        else 0.0,
                    }
                    for role in ("orchestrator", "subagent")
                },
                "total_tokens": int(
                    sum(prompt_tokens.values()) + sum(target_tokens.values())
                ),
                "total_assistant_turns": int(sum(assistant_turns.values())),
            },
            "datasets": {
                DATASET_NAME: {
                    "rows": int(sum(f["rows"] for f in files)),
                    "files": files,
                }
            },
            "contract": {
                "roles": ["orchestrator", "subagent"],
                "train_only": True,
                "ground_truth_included": False,
                "target_is_last_assistant_message": True,
                "prompt_tokens_masked_during_training": True,
            },
        }
        if manifest["counts"]["n_examples"] != sum(f["rows"] for f in files):
            raise RuntimeError("SFT example count mismatch")
        (tmp_dir / "sft_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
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


def load_sft_manifest(sft_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(sft_dir) / "sft_manifest.json").read_text(encoding="utf-8"))


def iter_sft_examples(sft_dir: str | Path) -> Iterator[dict[str, Any]]:
    directory = Path(sft_dir)
    manifest = load_sft_manifest(directory)
    for item in manifest["datasets"][DATASET_NAME]["files"]:
        with (directory / item["name"]).open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)


def validate_sft_dataset(sft_dir: str | Path) -> dict[str, Any]:
    """Verify file hashes, row counts, IDs, message shape, and metadata hygiene."""
    directory = Path(sft_dir)
    manifest = load_sft_manifest(directory)
    seen_ids: set[str] = set()
    seen_roots: set[str] = set()
    checked = 0
    by_role: dict[str, int] = {}
    for item in manifest["datasets"][DATASET_NAME]["files"]:
        path = directory / item["name"]
        if not path.exists():
            raise FileNotFoundError(f"SFT shard missing: {path}")
        if _file_sha256(path) != item["sha256"]:
            raise ValueError(f"SFT shard hash mismatch: {path.name}")
        rows = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                example = json.loads(line)
                _validate_example(example)
                eid = example["example_id"]
                if eid in seen_ids:
                    raise ValueError(f"duplicate SFT example_id: {eid}")
                seen_ids.add(eid)
                if example.get("schema_version") != SFT_SCHEMA_VERSION:
                    raise ValueError(f"example {eid}: bad schema_version")
                expected_id = sha256_json(["sft-example-v1", example["role"], example["metadata"]["pair_id"]])
                if eid != expected_id:
                    raise ValueError(f"example {eid}: example_id is not deterministic")
                if example["metadata"].get("pair_id") and example["role"] not in {"orchestrator", "subagent"}:
                    raise ValueError(f"example {eid}: unexpected role {example['role']!r}")
                seen_roots.add(str(example["metadata"]["root_uid"]))
                by_role[example["role"]] = by_role.get(example["role"], 0) + 1
                rows += 1
                checked += 1
        if rows != int(item["rows"]):
            raise ValueError(f"SFT shard {path.name}: rows={rows} != manifest {item['rows']}")
    counts = manifest["counts"]
    if checked != int(counts["n_examples"]):
        raise ValueError(f"SFT dataset rows={checked} != manifest n_examples={counts['n_examples']}")
    if by_role != counts["by_role"]:
        raise ValueError(f"SFT by_role={by_role} != manifest {counts['by_role']}")
    if len(seen_roots) != int(counts["n_roots"]):
        raise ValueError("SFT root count mismatch")
    if counts["n_examples"] != 2 * int(counts["n_pairs"]):
        raise ValueError("expected exactly two role examples per verified pair")
    return {
        "valid": True,
        "n_examples": checked,
        "n_pairs": int(counts["n_pairs"]),
        "n_roots": len(seen_roots),
        "by_role": by_role,
        "manifest": manifest,
    }


def sft_content_hash(sft_dir: str | Path) -> str:
    """Deterministic content hash of role examples independent of shard layout."""
    directory = Path(sft_dir)
    records = list(iter_sft_examples(directory))
    records.sort(key=lambda r: r["example_id"])
    return sha256_text("\n".join(canonical_json(r) for r in records))
