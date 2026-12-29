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


def test_sft_role_examples_carry_role_documents(tmp_path):
    """SFT prompts mirror labeling: orchestrator gets evidence-only, subagent gold+negatives."""
    from mas_labeling.corpus import CorpusBuilder, SQLiteCorpus
    from mas_labeling.partition import load_partition, negative_docids

    q = tmp_path / "qrels"
    q.mkdir()
    (q / "qrel_golds.txt").write_text("rootx Q0 g1 1\nrootx Q0 g2 1\n", encoding="utf-8")
    (q / "qrel_evidence.txt").write_text(
        "rootx Q0 g1 1\nrootx Q0 g2 1\nrootx Q0 b1 1\nrootx Q0 b2 1\n", encoding="utf-8"
    )
    corpus_path = tmp_path / "c.sqlite3"
    builder = CorpusBuilder(corpus_path)
    for docid in ("g1", "g2", "b1", "b2", "n1"):
        builder.add(docid, f"text of {docid}", f"url {docid}")
    builder.finish()
    corpus = SQLiteCorpus(corpus_path)
    partition = load_partition(q)
    neg = negative_docids(partition, corpus)
    assert neg == ["n1"]
    from mas_labeling.state import AgentState

    state = AgentState(query="Q?")
    pair = {
        "pair_id": "p1",
        "root_uid": "rootx",
        "split": "train",
        "passed": True,
        "state_pre": state.as_public_dict(),
        "state_pre_hash": state.state_hash(),
        "question": "what is X?",
        "answer": "A",
        "depth": 1,
        "candidate_idx": 0,
        "versions": {},
        "tokens": {},
        "generation": {},
    }
    examples = _build_pair_examples(
        pair,
        PromptRegistry.load_default(),
        SimpleTokenizer(),
        partition=partition,
        corpus=corpus,
        negative_docids_list=neg,
        context_budget_tokens=24000,
    )
    orch = examples[0][0]["messages"][1]["content"]
    sub = examples[1][0]["messages"][1]["content"]
    # orchestrator: bridges only (evidence minus gold), no gold/negatives
    assert "- docid b1:" in orch and "text of b1" in orch
    assert "- docid g1:" not in orch and "text of g1" not in orch
    assert "- docid n1:" not in orch
    # subagent: gold full texts + whole negatives; no evidence-only bridges
    assert "- docid g1:" in sub and "text of g1" in sub
    assert "- docid n1:" in sub and "text of n1" in sub
    assert "- docid b1:" not in sub and "text of b1" not in sub
    # headerless both roles
    for content in (orch, sub):
        assert "Start evidence documents:" not in content
        assert "Start golden documents:" not in content
        assert "Start negative documents:" not in content
        assert "negative documents" not in content.lower()
    corpus.close()
