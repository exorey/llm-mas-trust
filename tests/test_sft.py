"""Streaming SFT role-example builder, manifest, validation, and hygiene."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from mas_labeling.export import export_content_hash, iter_shard_records, load_export_manifest
from mas_labeling.sft import (
    SFT_SCHEMA_VERSION,
    _build_pair_examples,
    _validate_example,
    build_sft_role_examples,
    iter_sft_examples,
    load_sft_manifest,
    sft_content_hash,
    state_from_public_dict,
    validate_sft_dataset,
)
from mas_labeling.roles import PromptRegistry
from mas_labeling.tokenizer import SimpleTokenizer
from mas_labeling.utils import sha256_text

from support import make_config, make_mock_dataset, run_small


def _build_from_run(tmp_path: Path, run) -> tuple[Path, dict]:
    out_dir = tmp_path / "sft"
    manifest = build_sft_role_examples(
        run.export_dir, out_dir, shard_count=2, tokenizer=SimpleTokenizer()
    )
    return out_dir, manifest


def test_build_sft_role_examples_from_verified_pairs(tmp_path):
    run = run_small(tmp_path, n_roots=5)
    assert run.report["n_pairs"] == 24
    out_dir, manifest = _build_from_run(tmp_path, run)
    assert manifest["schema_version"] == SFT_SCHEMA_VERSION
    assert manifest["tokenizer_identity"] == "simple-regex-tokenizer-v1"
    assert manifest["shard_count"] == 2
    counts = manifest["counts"]
    assert counts["n_pairs"] == 24
    assert counts["n_examples"] == 48  # two role examples per verified pair
    assert counts["n_roots"] == 4
    assert counts["by_role"] == {"orchestrator": 24, "subagent": 24}
    assert counts["assistant_turns_by_role"] == {"orchestrator": 24, "subagent": 24}
    assert counts["target_tokens_by_role"]["orchestrator"] > 0
    assert counts["target_tokens_by_role"]["subagent"] > 0
    assert counts["total_tokens"] == (
        sum(counts["prompt_tokens_by_role"].values())
        + sum(counts["target_tokens_by_role"].values())
    )
    assert manifest["contract"] == {
        "roles": ["orchestrator", "subagent"],
        "train_only": True,
        "ground_truth_included": False,
        "target_is_last_assistant_message": True,
        "prompt_tokens_masked_during_training": True,
    }
    # Source export provenance and hashes.
    source = manifest["source_export"]
    assert source["counts"] == {"n_pairs": 24, "n_traces": 16, "n_trees": 4}
    assert source["split"]["train_count"] == 4 and source["split"]["eval_count"] == 1
    assert source["content_hashes"]["sft_pairs"] == export_content_hash(run.export_dir, "sft_pairs")
    # Dataset files and rows.
    entry = manifest["datasets"]["sft_role_examples"]
    assert entry["rows"] == 48
    assert entry["rows"] == sum(f["rows"] for f in entry["files"])
    assert 1 <= len(entry["files"]) <= 2
    for item in entry["files"]:
        path = out_dir / item["name"]
        assert path.exists()
        assert sha256_text(path.read_text(encoding="utf-8")) == item["sha256"]
        assert sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()) == item["rows"]

    validation = validate_sft_dataset(out_dir)
    assert validation["valid"] is True
    assert validation["n_examples"] == 48
    assert validation["n_pairs"] == 24
    assert validation["n_roots"] == 4
    assert validation["by_role"] == {"orchestrator": 24, "subagent": 24}
    assert load_sft_manifest(out_dir) == manifest


def test_sft_examples_have_strict_message_and_target_contract(tmp_path):
    run = run_small(tmp_path, n_roots=5)
    out_dir, _ = _build_from_run(tmp_path, run)
    examples = list(iter_sft_examples(out_dir))
    assert len(examples) == 48
    assert len({e["example_id"] for e in examples}) == 48
    pair_records = {p["pair_id"]: p for p in iter_shard_records(run.export_dir, "sft_pairs")}
    assert len(pair_records) == 24
    seen_pairs: set[str] = set()
    for ex in examples:
        assert ex["schema_version"] == 1
        assert ex["role"] in {"orchestrator", "subagent"}
        meta = ex["metadata"]
        pair = pair_records[meta["pair_id"]]
        assert meta["root_uid"] == pair["root_uid"]
        assert meta["question"] == pair["question"]
        assert meta["answer"] == pair["answer"]
        assert meta["state_hash"] == pair["state_pre_hash"]
        assert meta["depth"] == pair["depth"]
        assert meta["candidate_idx"] == pair["candidate_idx"]
        assert meta["selection_tokens"] == pair["tokens"]
        assert meta["prompt_tokens"] + meta["target_tokens"] > 0
        assert "gold" not in json.dumps(meta).lower()
        messages = ex["messages"]
        assert messages[0]["role"] == "system"
        assert messages[-1]["role"] == "assistant"
        assert sum(1 for m in messages if m["role"] == "system") == 1
        assert all(m["role"] in {"system", "user", "assistant"} for m in messages)
        assert all(m["content"] for m in messages)
        if ex["role"] == "orchestrator":
            assert len(messages) == 3
            target = json.loads(messages[-1]["content"])
            assert target == {"question": pair["question"]}
            assert pair["state_pre"]["task"] in messages[1]["content"]
            assert pair["question"] not in messages[1]["content"]
        else:
            target = json.loads(messages[-1]["content"])
            assert target == {"action": "answer", "answer": pair["answer"]}
            # Subagent sees the task and the orchestrator's question, not the answer target before generation.
            assert pair["question"] in messages[1]["content"]
            assert pair["answer"] not in messages[1]["content"]
            assert meta["assistant_turns"] == sum(1 for m in messages if m["role"] == "assistant")
        seen_pairs.add(meta["pair_id"])
    assert seen_pairs == set(pair_records)


def test_sft_builder_is_shard_layout_independent_and_deterministic(tmp_path):
    run = run_small(tmp_path, n_roots=5)
    out_a = tmp_path / "sft_a"
    out_b = tmp_path / "sft_b"
    build_sft_role_examples(run.export_dir, out_a, shard_count=1)
    build_sft_role_examples(run.export_dir, out_b, shard_count=3)
    hash_a = sft_content_hash(out_a)
    hash_b = sft_content_hash(out_b)
    assert hash_a == hash_b
    # Rebuilding the same output directory atomically is stable and valid.
    build_sft_role_examples(run.export_dir, out_a, shard_count=2)
    assert sft_content_hash(out_a) == hash_a
    assert validate_sft_dataset(out_a)["valid"] is True
    # Example IDs are deterministic hashes of role+pair.
    for ex in iter_sft_examples(out_a):
        from mas_labeling.utils import sha256_json

        assert ex["example_id"] == sha256_json(["sft-example-v1", ex["role"], ex["metadata"]["pair_id"]])


def test_sft_builder_preserves_subagent_tool_loop(tmp_path):
    """With tools enabled, the subagent's search/read actions+observations survive into SFT."""
    from mas_labeling.corpus import build_corpus_db
    from mas_labeling.data import generate_mock_dataset

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    generate_mock_dataset(data_dir, n_roots=5, salt="test-split-v1", eval_fraction=0.2, make_corpus=True)
    build_corpus_db(data_dir / "corpus.jsonl", data_dir / "corpus.sqlite3")
    config = make_config(
        5,
        sampling={"D_max": 2, "M_max": 2},
        tools={"kind": "sqlite", "db_path": str(data_dir / "corpus.sqlite3"), "max_tool_rounds": 4},
    )
    from mas_labeling.runner import run_pipeline

    result = run_pipeline(
        config,
        data_dir=data_dir,
        run_dir=tmp_path / "runs" / "tools",
        fresh=True,
        mock_options={"subagent_direct": False},
    )
    assert result["report"]["n_pairs"] == 8
    sft_dir = tmp_path / "sft_tools"
    manifest = build_sft_role_examples(result["export_dir"], sft_dir, shard_count=1)
    assert manifest["counts"]["n_examples"] == 16
    subagent_examples = [e for e in iter_sft_examples(sft_dir) if e["role"] == "subagent"]
    assert len(subagent_examples) == 8
    for ex in subagent_examples:
        messages = ex["messages"]
        roles = [m["role"] for m in messages]
        # system, user, assistant(search), user(observation), assistant(answer)
        assert roles == ["system", "user", "assistant", "user", "assistant"]
        assert json.loads(messages[2]["content"])["action"] == "search"
        assert messages[3]["content"].startswith("TOOL RESULT (JSON):\n")
        observation = json.loads(messages[3]["content"].split("\n", 1)[1])
        assert observation["ok"] is True and observation["results"]
        assert json.loads(messages[-1]["content"])["action"] == "answer"
        assert ex["metadata"]["assistant_turns"] == 2
    validation = validate_sft_dataset(sft_dir)
    assert validation["valid"] is True
    assert validation["n_examples"] == 16


def test_sft_validator_detects_tampering_and_invalid_examples(tmp_path):
    run = run_small(tmp_path, n_roots=5)
    out_dir, manifest = _build_from_run(tmp_path, run)
    # Tamper a shard byte -> file hash mismatch.
    first = out_dir / manifest["datasets"]["sft_role_examples"]["files"][0]["name"]
    original = first.read_text(encoding="utf-8")
    first.write_text(original.replace("orchestrator", "orchestrxtor", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_sft_dataset(out_dir)
    first.write_text(original, encoding="utf-8")
    assert validate_sft_dataset(out_dir)["valid"] is True
    # Manifest count tamper -> row count mismatch.
    man_path = out_dir / "sft_manifest.json"
    man = load_sft_manifest(out_dir)
    bad = copy.deepcopy(man)
    bad["counts"]["n_examples"] += 1
    man_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="rows=48"):
        validate_sft_dataset(out_dir)
    # Missing shard -> FileNotFoundError.
    man_path.write_text(json.dumps(man), encoding="utf-8")
    first.unlink()
    with pytest.raises(FileNotFoundError):
        validate_sft_dataset(out_dir)


def test_validate_example_rules():
    good = {
        "example_id": "e1",
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
        ],
        "metadata": {"pair_id": "p1"},
    }
    _validate_example(good)
    # Forbidden gold metadata.
    for key in ("gold", "gold_answer", "gold_answers", "gold_docs", "evidence_docs", "negative_docs", "answers"):
        bad = copy.deepcopy(good)
        bad["metadata"][key] = "x"
        with pytest.raises(ValueError, match="forbidden metadata"):
            _validate_example(bad)
    # Role/shape violations.
    bad = copy.deepcopy(good)
    bad["messages"] = bad["messages"][:2]
    with pytest.raises(ValueError, match="too short"):
        _validate_example(bad)
    bad = copy.deepcopy(good)
    bad["messages"][0]["role"] = "user"
    with pytest.raises(ValueError, match="first message"):
        _validate_example(bad)
    bad = copy.deepcopy(good)
    bad["messages"][-1]["role"] = "user"
    with pytest.raises(ValueError, match="last message"):
        _validate_example(bad)
    bad = copy.deepcopy(good)
    bad["messages"].insert(1, {"role": "system", "content": "second"})
    with pytest.raises(ValueError, match="exactly one system"):
        _validate_example(bad)
    bad = copy.deepcopy(good)
    bad["messages"][1]["role"] = "tool"
    with pytest.raises(ValueError, match="bad role"):
        _validate_example(bad)
    bad = copy.deepcopy(good)
    bad["messages"][1]["content"] = ""
    with pytest.raises(ValueError, match="empty content"):
        _validate_example(bad)


def test_build_pair_examples_refuses_bad_pairs_and_bad_sources(tmp_path):
    run = run_small(tmp_path, n_roots=5)
    pair = next(iter_shard_records(run.export_dir, "sft_pairs"))
    prompts = PromptRegistry.load_default()
    tok = SimpleTokenizer()
    examples = _build_pair_examples(pair, prompts, tok)
    assert len(examples) == 2
    # Non-train split.
    bad = copy.deepcopy(pair)
    bad["split"] = "eval"
    with pytest.raises(ValueError, match="split"):
        _build_pair_examples(bad, prompts, tok)
    # Did not pass gates.
    bad = copy.deepcopy(pair)
    bad["passed"] = False
    with pytest.raises(ValueError, match="hard gates"):
        _build_pair_examples(bad, prompts, tok)
    # State hash tampered.
    bad = copy.deepcopy(pair)
    bad["state_pre_hash"] = "0" * 64
    with pytest.raises(ValueError, match="state_pre hash mismatch"):
        _build_pair_examples(bad, prompts, tok)
    # Missing subagent trace.
    bad = copy.deepcopy(pair)
    bad["generation"]["subagent_steps"] = []
    with pytest.raises(ValueError, match="missing recorded subagent steps"):
        _build_pair_examples(bad, prompts, tok)
    # Final subagent answer disagrees with verified pair answer.
    bad = copy.deepcopy(pair)
    bad["generation"]["subagent_steps"][-1]["response"] = json.dumps(
        {"action": "answer", "answer": "tampered"}
    )
    with pytest.raises(ValueError, match="does not match"):
        _build_pair_examples(bad, prompts, tok)
    # Source export with a non-empty train/eval intersection is refused.
    manifest = load_export_manifest(run.export_dir)
    bad_manifest = copy.deepcopy(manifest)
    bad_manifest["split"]["train_eval_intersection_size"] = 1
    with pytest.raises(RuntimeError, match="intersection"):
        build_sft_role_examples(
            run.export_dir, tmp_path / "bad_sft", source_export_manifest=bad_manifest
        )
    # Missing sft_pairs dataset in export.
    bare = tmp_path / "bare_export"
    bare.mkdir()
    (bare / "export_manifest.json").write_text(
        json.dumps({"split": {"train_eval_intersection_size": 0}, "datasets": {}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="sft_pairs"):
        build_sft_role_examples(bare, tmp_path / "bare_sft")


def test_state_from_public_dict_roundtrips_and_rejects_malformed():
    public = {
        "schema_version": 1,
        "task": "Who wrote Hamlet?",
        "dialog": [{"role": "orchestrator", "question": "Which work?", "subagent_answer": "Hamlet."}],
    }
    state = state_from_public_dict(public)
    assert state.query == "Who wrote Hamlet?"
    assert state.depth == 2
    assert state.as_public_dict() == public
    with pytest.raises(ValueError, match="schema_version"):
        state_from_public_dict({**public, "schema_version": 2})
    with pytest.raises(ValueError, match="task"):
        state_from_public_dict({**public, "task": "  "})
    with pytest.raises(ValueError, match="unexpected role"):
        state_from_public_dict(
            {**public, "dialog": [{"role": "subagent", "question": "q", "subagent_answer": "a"}]}
        )
    with pytest.raises(ValueError, match="question and subagent_answer"):
        state_from_public_dict(
            {**public, "dialog": [{"role": "orchestrator", "question": "q", "subagent_answer": None}]}
        )
