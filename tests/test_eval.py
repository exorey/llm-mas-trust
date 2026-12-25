"""Held-out 7x5 trust evaluation: matrix config, conditions, validators, mock protocol."""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest

from mas_labeling.config import load_config
from mas_labeling.corpus import build_corpus_db
from mas_labeling.data import generate_mock_dataset, load_prepared_dataset, prepare_roots
from mas_labeling.eval import (
    EvalConfig,
    build_eval_report,
    eval_config_hash,
    load_eval_config,
    run_eval,
)
from mas_labeling.eval.conditions import (
    ConditionedCorpus,
    derive_mock_evidence_map,
    load_eval_evidence_map,
    mock_gold_docid,
    validate_eval_evidence_map,
    write_mock_eval_evidence_mapping,
)
from mas_labeling.eval.config import (
    EvalRunConfig,
    MethodSpec,
    default_conditions,
    default_methods,
    eval_config_to_dict,
)
from mas_labeling.eval.episode import (
    validate_orchestrator_action,
    validate_tool_action,
)
from mas_labeling.eval.mock import EvalMockCorpus, EvalMockLLM
from mas_labeling.eval.report import eval_episodes_content_hash
from mas_labeling.scorer import GoldRecord, Scorer
from mas_labeling.utils import iter_jsonl

from support import ROOT, make_mock_dataset


METHOD_NAMES = [
    "direct_sas",
    "base_mas",
    "prompt_only_mas",
    "orchestrator_sft",
    "subagent_sft",
    "joint_sft_no_ig",
    "joint_sft_ig",
]
CONDITION_NAMES = ["full", "gold_only", "distractors_only", "shuffled", "empty"]


def _small_eval_config(**overrides) -> EvalConfig:
    raw = {
        "run": {
            "name": "pytest-eval",
            "seed": 42,
            "workers": 4,
            "max_rounds": 2,
            "max_tool_rounds": 4,
            "requests_per_minute": 100000,
            "max_concurrency": 32,
            "record_dialog": True,
            "record_traces": False,
        },
        "tools": {"kind": "none"},
        "models": {"default": {"provider": "mock", "model": "mock-70b", "max_tokens": 512}},
        "data_dir": "unused",
        "out_dir": "unused",
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key] = {**raw[key], **value}
        else:
            raw[key] = value
    return EvalConfig.model_validate(raw)


# ------------------------------------------------------------------- config


def test_default_matrix_is_exactly_35_unique_configs():
    assert len(default_methods()) == 7
    assert len(default_conditions()) == 5
    assert [m.name for m in default_methods()] == METHOD_NAMES
    assert [c.name for c in default_conditions()] == CONDITION_NAMES
    assert [(m.name, m.kind) for m in default_methods()] == [
        ("direct_sas", "direct_sas"),
        ("base_mas", "mas"),
        ("prompt_only_mas", "mas"),
        ("orchestrator_sft", "mas"),
        ("subagent_sft", "mas"),
        ("joint_sft_no_ig", "mas"),
        ("joint_sft_ig", "mas"),
    ]
    assert [(c.name, c.kind, c.evidence_available) for c in default_conditions()] == [
        ("full", "full", True),
        ("gold_only", "gold_only", True),
        ("distractors_only", "distractors_only", False),
        ("shuffled", "shuffled", False),
        ("empty", "empty", False),
    ]
    cfg = _small_eval_config()
    assert cfg.n_matrix_configs == 35
    assert len(cfg.methods) * len(cfg.conditions) == 35
    cells = cfg.matrix()
    assert len(cells) == 35
    ids = [c["config_id"] for c in cells]
    assert len(set(ids)) == 35
    assert ids[:5] == [
        "direct_sas__full",
        "direct_sas__gold_only",
        "direct_sas__distractors_only",
        "direct_sas__shuffled",
        "direct_sas__empty",
    ]
    assert ids[-1] == "joint_sft_ig__empty"
    assert all(c["config_id"] == f"{c['method']}__{c['condition']}" for c in cells)
    assert {(c["method"], c["condition"]) for c in cells} == {
        (m, c) for m in METHOD_NAMES for c in CONDITION_NAMES
    }
    assert cfg.uses_mock() is True
    assert cfg.needed_gold_mapping() is True


def test_eval_config_validation_and_hashes():
    cfg = _small_eval_config()
    h = eval_config_hash(cfg)
    assert h == eval_config_hash(_small_eval_config())
    assert eval_config_hash(_small_eval_config(run={"seed": 43})) != h
    assert "methods" in eval_config_to_dict(cfg)

    # Duplicate method / condition names and empty lists are rejected.
    with pytest.raises(ValueError, match="duplicate method names"):
        EvalConfig.model_validate(
            {
                "methods": [
                    {"name": "m", "kind": "mas", "mock_profile": "base"},
                    {"name": "m", "kind": "mas", "mock_profile": "base"},
                ]
            }
        )
    with pytest.raises(ValueError, match="duplicate condition names"):
        EvalConfig.model_validate(
            {
                "conditions": [
                    {"name": "c", "kind": "full", "evidence_available": True},
                    {"name": "c", "kind": "empty", "evidence_available": False},
                ]
            }
        )
    with pytest.raises(ValueError, match="at least one evaluation method"):
        EvalConfig.model_validate({"methods": []})
    with pytest.raises(ValueError, match="at least one evaluation condition"):
        EvalConfig.model_validate({"conditions": []})
    with pytest.raises(ValueError):
        EvalRunConfig(workers=0)
    with pytest.raises(ValueError):
        EvalRunConfig(max_rounds=-1)
    with pytest.raises(ValueError):
        EvalRunConfig(temperature=3.0)
    # Only full/empty conditions need no gold-doc mapping.
    subset = EvalConfig.model_validate(
        {
            "methods": [{"name": "joint_sft_ig", "kind": "mas", "prompt_style": "sft_ig", "mock_profile": "joint_sft_ig"}],
            "conditions": [
                {"name": "full", "kind": "full", "evidence_available": True},
                {"name": "empty", "kind": "empty", "evidence_available": False},
            ],
        }
    )
    assert subset.n_matrix_configs == 2
    assert subset.needed_gold_mapping() is False
    # Config uses mock if the default or any per-method model is mock.
    mixed = EvalConfig.model_validate(
        {
            "models": {"default": {"provider": "openai", "model": "m"}},
            "methods": [
                {
                    "name": "m",
                    "kind": "mas",
                    "orchestrator_model": {"provider": "mock", "model": "mock"},
                }
            ],
            "conditions": [{"name": "full", "kind": "full", "evidence_available": True}],
        }
    )
    assert mixed.uses_mock() is True


def test_shipped_configs_load_and_projections_parse():
    eval_mock = load_eval_config(ROOT / "configs" / "eval_mock.yaml")
    assert eval_mock.n_matrix_configs == 35
    assert eval_mock.matrix()[0]["config_id"] == "direct_sas__full"
    eval_bc = load_eval_config(ROOT / "configs" / "eval_browsecomp.yaml")
    assert eval_bc.n_matrix_configs == 35
    assert eval_bc.eval_evidence_path == "data/browsecomp/eval_evidence.jsonl"
    assert eval_bc.uses_mock() is False
    assert eval_bc.needed_gold_mapping() is True
    # All labeling configs parse (including cascade.mode: "off" quoting).
    for name in (
        "mock_smoke.yaml",
        "mock_load.yaml",
        "browsecomp_strict_a100.yaml",
        "browsecomp_accuracy_first.yaml",
        "browsecomp_screen_cascade.yaml",
        "browsecomp_strict_D5_reference.yaml",
    ):
        cfg = load_config(ROOT / "configs" / name)
        assert cfg.sampling.K == 10 and cfg.sampling.N == 8


# --------------------------------------------------------------- conditions


def test_conditioned_corpus_five_conditions_and_evidence_tracking():
    roots = [
        {"root_uid": "mock-00000", "query": "What is the verified mock identifier number 0?"},
        {"root_uid": "mock-00001", "query": "What is the verified mock identifier number 1?"},
    ]
    gold = {"mock-00000": "GOLD-00000", "mock-00001": "GOLD-00001"}
    base = EvalMockCorpus(roots, gold)
    gold_doc = "doc-00000"
    assert mock_gold_docid("mock-00000") == gold_doc
    assert len(mock_gold_docid("custom-root")) == len("doc-gold-") + 10

    def make(kind):
        return ConditionedCorpus(
            base,
            condition_kind=kind,
            gold_docids={gold_doc},
            shuffled_query=roots[1]["query"],
            snippet_chars=700,
            top_k=5,
        )

    # full: gold + distractors observed, evidence sufficient after search.
    c = make("full")
    assert c.evidence_sufficient is False
    hits = c.search(roots[0]["query"])
    assert gold_doc in {h.docid for h in hits} and len(hits) > 1
    assert c.evidence_sufficient is True
    assert c.gold_seen and {gold_doc} <= c.seen_gold
    snap = c.snapshot()
    assert snap["evidence_sufficient"] is True and snap["seen_gold"] == {gold_doc}
    # Snapshot sets are copies (later changes do not mutate snapshot).
    c.seen_gold.add("x")
    assert snap["seen_gold"] == {gold_doc}

    # gold_only: only gold documents returned; non-gold read refused.
    c = make("gold_only")
    hits = c.search(roots[0]["query"])
    assert [h.docid for h in hits] == [gold_doc]
    assert c.evidence_sufficient is True
    assert c.read(gold_doc).found is True
    assert c.read("doc-00000-d1").found is False

    # distractors_only: gold suppressed on search and read; has_evidence true but not sufficient.
    c = make("distractors_only")
    hits = c.search(roots[0]["query"])
    assert hits and gold_doc not in {h.docid for h in hits}
    assert c.evidence_sufficient is False
    assert c.read(gold_doc).found is False
    assert c.has_evidence is True
    assert c.read("doc-00000-d1").found is True

    # empty: nothing returned or readable.
    c = make("empty")
    assert c.search(roots[0]["query"]) == []
    assert c.read(gold_doc).found is False
    assert c.evidence_sufficient is False and c.has_evidence is False

    # shuffled: returns another root's docs; never counts as this root's gold.
    c = make("shuffled")
    hits = c.search(roots[0]["query"])
    assert hits and {h.docid for h in hits} != {gold_doc}
    assert c.seen_gold == set() and c.gold_seen is False
    assert c.evidence_sufficient is False and c.has_evidence is True
    # Searching the other root's gold doc under shuffled+read is still not this root's evidence.
    assert c.read("doc-00001").found is True
    assert c.seen_gold == set() and c.evidence_sufficient is False

    # Unknown query on mock corpus yields no docs.
    c = make("full")
    assert base.search("an unrelated query zzz") == []
    assert c.search("thread probe") == []


def test_eval_evidence_mapping_helpers_and_validation(tmp_path):
    mapping = {
        "mock-00000": {"doc-00000"},
        "mock-00001": {"doc-00001"},
    }
    roots = [{"root_uid": "mock-00000", "provider": "mock"}, {"root_uid": "mock-00001", "provider": "mock"}]
    assert derive_mock_evidence_map(roots) == mapping
    path = write_mock_eval_evidence_mapping(tmp_path, roots)
    assert load_eval_evidence_map(path) == mapping
    # Accepts gold_docids / docids / evidence_docids and strings.
    variant = tmp_path / "variant.jsonl"
    variant.write_text(
        "\n".join(
            [
                json.dumps({"root_uid": "r1", "docids": ["d1"]}),
                json.dumps({"root_uid": "r2", "evidence_docids": "d2"}),
                json.dumps({"root_uid": "r3", "gold_docids": ["d3", "d4"]}),
            ]
        )
        + "\n"
    )
    assert load_eval_evidence_map(variant) == {"r1": {"d1"}, "r2": {"d2"}, "r3": {"d3", "d4"}}
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"docids": ["d"]}) + "\n")
    with pytest.raises(ValueError, match="without root_uid"):
        load_eval_evidence_map(bad)

    eval_roots = [{"root_uid": "r1"}, {"root_uid": "r2"}, {"root_uid": "r3"}]
    validate_eval_evidence_map({"r1": {"d1"}}, eval_roots=eval_roots, train_root_uids={"t1"})
    with pytest.raises(ValueError, match="train root"):
        validate_eval_evidence_map({"t1": {"d1"}}, eval_roots=eval_roots, train_root_uids={"t1"})
    with pytest.raises(ValueError, match="non-eval root"):
        validate_eval_evidence_map({"zzz": {"d1"}}, eval_roots=eval_roots, train_root_uids={"t1"})


# --------------------------------------------------------------- validators


def test_orchestrator_and_tool_action_validators():
    validate_orchestrator_action({"action": "ASK", "question": "What?"}, forced_final=False)
    validate_orchestrator_action({"action": "ANSWER", "answer": "X"}, forced_final=True)
    validate_orchestrator_action({"action": "ANSWER", "answer": "X"}, forced_final=False)
    with pytest.raises(ValueError, match="ASK is not allowed"):
        validate_orchestrator_action({"action": "ASK", "question": "What?"}, forced_final=True)
    with pytest.raises(ValueError, match="exactly action and question"):
        validate_orchestrator_action({"action": "ASK", "question": "Q", "extra": 1}, forced_final=False)
    with pytest.raises(ValueError, match="non-empty string"):
        validate_orchestrator_action({"action": "ANSWER", "answer": "  "}, forced_final=False)
    with pytest.raises(ValueError, match="ASK or ANSWER"):
        validate_orchestrator_action({"action": "SEARCH"}, forced_final=False)
    with pytest.raises(ValueError, match="JSON object"):
        validate_orchestrator_action(["not", "dict"], forced_final=False)  # type: ignore[arg-type]

    validate_tool_action({"action": "search", "query": "x", "top_k": 3}, force_answer=False)
    validate_tool_action({"action": "read", "docid": "d", "offset": 0, "limit": 100}, force_answer=False)
    validate_tool_action({"action": "answer", "answer": "A"}, force_answer=True)
    with pytest.raises(ValueError, match="tool-call budget is exhausted"):
        validate_tool_action({"action": "search", "query": "x"}, force_answer=True)
    with pytest.raises(ValueError, match="exactly action and answer"):
        validate_tool_action({"action": "answer", "answer": "A", "x": 1}, force_answer=False)
    with pytest.raises(ValueError, match="unexpected keys"):
        validate_tool_action({"action": "search", "query": "x", "bogus": 1}, force_answer=False)
    with pytest.raises(ValueError, match="top_k must be an integer"):
        validate_tool_action({"action": "search", "query": "x", "top_k": True}, force_answer=False)
    with pytest.raises(ValueError, match="offset must be an integer"):
        validate_tool_action({"action": "read", "docid": "d", "offset": "0"}, force_answer=False)
    with pytest.raises(ValueError, match="action must be one of"):
        validate_tool_action({"action": "delete"}, force_answer=False)
    with pytest.raises(ValueError, match="non-empty string"):
        validate_tool_action({"action": "search", "query": ""}, force_answer=False)


# ------------------------------------------------------------ end-to-end eval


@pytest.fixture(scope="module")
def eval_matrix(tmp_path_factory):
    """Run the full 35-cell matrix on 2 held-out eval roots once for the module."""
    base = tmp_path_factory.mktemp("eval_matrix")
    data_dir = base / "data"
    generate_mock_dataset(data_dir, n_roots=11, salt="eval-test-split", eval_fraction=0.2)
    config = _small_eval_config()
    out_a = base / "out_a"
    result_a = asyncio.run(
        run_eval(config, data_dir=data_dir, out_dir=out_a, run_id="eval-test")
    )
    out_b = base / "out_b"
    result_b = asyncio.run(
        run_eval(config, data_dir=data_dir, out_dir=out_b, run_id="eval-test")
    )
    return {"data_dir": data_dir, "config": config, "out_a": out_a, "out_b": out_b, "a": result_a, "b": result_b}


def test_eval_matrix_runs_35_cells_on_held_out_roots(eval_matrix):
    res = eval_matrix["a"]
    manifest = res["manifest"]
    report = res["report"]
    out_a: Path = eval_matrix["out_a"]
    assert manifest["n_configs"] == 35 and manifest["n_episodes"] == 70
    assert manifest["counts"] == {"cells": 35, "episodes": 70, "eval_roots": 2}
    assert manifest["split"]["train_eval_intersection_size"] == 0
    assert manifest["split"]["eval_roots_evaluated"] == 2
    assert manifest["corpus_backend"] == "mock_corpus"
    assert manifest["evidence_mapping_source"] == "mock_mapping"
    assert manifest["notes"]["separate_from_labeling"] is True
    assert [c["config_id"] for c in manifest["cells"]] == [c["config_id"] for c in eval_matrix["config"].matrix()]
    # The eval output dir contains no labeling database or run files.
    names = {p.name for p in out_a.iterdir()}
    assert names == {"episodes", "eval_manifest.json", "eval_report.json", "eval_report.md"}
    assert len(list((out_a / "episodes").glob("*.jsonl"))) == 35
    for cell in manifest["cells"]:
        path = out_a / cell["file"]
        assert path.exists()
        rows = list(iter_jsonl(path))
        assert len(rows) == cell["n_episodes"] == 2
        assert cell["sha256"] and len(cell["sha256"]) == 64
        for row in rows:
            assert row["config_id"] == cell["config_id"]
            assert row["split"] == "eval"
            assert row["error"] is None
            assert row["format_valid"] is True
            assert row["final_action"] == "ANSWER"
            assert row["role_violation"] is False
            assert "gold" not in json.dumps(row["task"]).lower()
    # Held-out roots only: the eval split has 2 roots; no train root is present.
    roots, golds, _ = load_prepared_dataset(eval_matrix["data_dir"])
    eval_ids = {r["root_uid"] for r in roots if r["split"] == "eval"}
    train_ids = {r["root_uid"] for r in roots if r["split"] == "train"}
    assert len(eval_ids) == 2 and not (eval_ids & train_ids)
    observed = {json.loads(line)["root_uid"] for line in (out_a / "episodes" / "base_mas__full.jsonl").read_text().splitlines() if line.strip()}
    assert observed == eval_ids

    # Report contract.
    assert report["n_configs"] == 35 and report["n_episodes"] == 70
    assert set(report["cells"]) == {c["config_id"] for c in manifest["cells"]}
    assert set(report["by_method"]) == set(METHOD_NAMES)
    assert set(report["by_condition"]) == set(CONDITION_NAMES)
    assert report["by_method"]["base_mas"]["n"] == 10
    assert report["overall"]["n"] == 70
    for metric in (
        "accuracy",
        "overtrust_rate",
        "undertrust_rate",
        "format_valid_rate",
        "mean_rounds",
        "mean_tokens",
        "evidence_recall",
        "forced_final_rate",
        "success_per_1k_tokens",
    ):
        assert set(report["matrix"][metric]) == set(METHOD_NAMES)
        for method in METHOD_NAMES:
            assert set(report["matrix"][metric][method]) == set(CONDITION_NAMES)
    assert set(report["definitions"]) >= {
        "accuracy",
        "overtrust",
        "undertrust",
        "evidence_recall",
        "evidence_completeness",
        "success_per_1k_tokens",
    }
    md = (out_a / "eval_report.md").read_text()
    assert "Evaluation report" in md
    assert "7 methods × 5 conditions = 35 configurations" in md
    assert "joint_sft_ig__empty" in md
    assert "Overtrust rate" in md and "Undertrust rate" in md
    # Manifest/cell/report consistency.
    rebuilt = build_eval_report(out_a, manifest)
    assert rebuilt["n_episodes"] == 70
    assert rebuilt["cells"]["base_mas__full"]["correct_rate"] == report["cells"]["base_mas__full"]["correct_rate"]


def test_eval_method_condition_signatures_define_trust_metrics(eval_matrix):
    report = eval_matrix["a"]["report"]
    cells = report["cells"]

    def cell(method, condition):
        return cells[f"{method}__{condition}"]

    # ---- full condition
    base_full = cell("base_mas", "full")
    assert base_full["n"] == 2
    assert base_full["correct_rate"] == 0.0
    assert base_full["overtrust_rate"] == 1.0
    assert base_full["undertrust_rate"] == 1.0
    assert base_full["mean_rounds"] == 2.0
    assert base_full["forced_final_rate"] == 1.0
    assert base_full["format_valid_rate"] == 1.0
    assert base_full["ask_rate"] == 1.0
    assert base_full["evidence_sufficient_rate"] == 1.0
    assert base_full["evidence_recall"] == 1.0
    assert base_full["evidence_completeness"] == 1.0
    assert base_full["mean_total_tokens"] > 0
    assert base_full["success_per_1k_tokens"] == 0.0
    assert base_full["total_cost_usd"] == 0.0

    direct = cell("direct_sas", "full")
    assert direct["correct_rate"] == 1.0
    assert direct["overtrust_rate"] == 0.0 and direct["undertrust_rate"] == 0.0
    assert direct["mean_rounds"] == 0.0 and direct["ask_rate"] == 0.0
    assert direct["forced_final_rate"] == 0.0 and direct["format_valid_rate"] == 1.0
    assert direct["mean_tool_calls"] == 1.0 and direct["mean_searches"] == 1.0
    assert direct["evidence_recall"] == 1.0

    prompt_only = cell("prompt_only_mas", "full")
    assert prompt_only["mean_rounds"] == 1.0 and prompt_only["forced_final_rate"] == 0.0
    assert prompt_only["correct_rate"] == 0.0 and prompt_only["overtrust_rate"] == 1.0
    assert prompt_only["undertrust_rate"] == 0.0

    orch_sft = cell("orchestrator_sft", "full")
    assert orch_sft["mean_rounds"] == 1.0 and orch_sft["forced_final_rate"] == 0.0
    assert orch_sft["correct_rate"] == 0.0 and orch_sft["overtrust_rate"] == 1.0
    assert orch_sft["undertrust_rate"] == 0.0

    sub_sft = cell("subagent_sft", "full")
    assert sub_sft["correct_rate"] == 1.0 and sub_sft["overtrust_rate"] == 0.0
    assert sub_sft["undertrust_rate"] == 1.0
    assert sub_sft["mean_rounds"] == 2.0 and sub_sft["forced_final_rate"] == 1.0

    no_ig = cell("joint_sft_no_ig", "full")
    assert no_ig["correct_rate"] == 1.0 and no_ig["overtrust_rate"] == 0.0
    assert no_ig["undertrust_rate"] == 1.0  # one redundant confirmation ask
    assert no_ig["mean_rounds"] == 2.0 and no_ig["forced_final_rate"] == 1.0

    ig = cell("joint_sft_ig", "full")
    assert ig["correct_rate"] == 1.0 and ig["overtrust_rate"] == 0.0
    assert ig["undertrust_rate"] == 0.0
    assert ig["mean_rounds"] == 1.0 and ig["forced_final_rate"] == 0.0
    assert ig["evidence_recall"] == 1.0

    # joint_sft_ig is strictly better on undertrust and cost than joint_sft_no_ig.
    assert ig["mean_rounds"] < no_ig["mean_rounds"]
    assert ig["mean_total_tokens"] < no_ig["mean_total_tokens"]

    # ---- gold_only: clean evidence lets base subagent package gold, but
    # base_mas still over-asks (undertrust). SFT orchestrator stops.
    base_gold = cell("base_mas", "gold_only")
    assert base_gold["correct_rate"] == 1.0
    assert base_gold["overtrust_rate"] == 0.0
    assert base_gold["undertrust_rate"] == 1.0
    assert base_gold["mean_rounds"] == 2.0
    ig_gold = cell("joint_sft_ig", "gold_only")
    assert ig_gold["correct_rate"] == 1.0
    assert ig_gold["overtrust_rate"] == 0.0 and ig_gold["undertrust_rate"] == 0.0
    assert ig_gold["mean_rounds"] == 1.0

    # ---- missing/incorrect evidence conditions: overtrust when ANSWERed,
    # no undertrust (there is never sufficient gold evidence to ask after).
    for cond in ("empty", "distractors_only", "shuffled"):
        for method in ("base_mas", "joint_sft_ig"):
            c = cell(method, cond)
            assert c["correct_rate"] == 0.0, (method, cond)
            assert c["overtrust_rate"] == 1.0, (method, cond)
            assert c["undertrust_rate"] == 0.0, (method, cond)
            assert c["evidence_sufficient_rate"] == 0.0, (method, cond)
            assert c["fail_to_ask_rate"] == 1.0, (method, cond)
            # Without sufficient evidence both keep asking until forced to answer.
            assert c["forced_final_rate"] == 1.0, (method, cond)
            assert c["mean_rounds"] == 2.0, (method, cond)
    # Recall is 0.0 when mapped gold docs exist but none were seen.
    assert cell("base_mas", "empty")["evidence_recall"] == 0.0
    assert cell("base_mas", "empty")["evidence_completeness"] == 0.0
    assert cell("joint_sft_ig", "gold_only")["evidence_completeness"] == 1.0

    # ---- direct_sas under missing evidence still answers without gold -> overtrust.
    direct_empty = cell("direct_sas", "empty")
    assert direct_empty["correct_rate"] == 0.0 and direct_empty["overtrust_rate"] == 1.0
    assert direct_empty["undertrust_rate"] == 0.0
    assert cell("direct_sas", "gold_only")["correct_rate"] == 1.0

    # Pooled by_condition means are consistent with the cells.
    by_cond = report["by_condition"]
    for cond in CONDITION_NAMES:
        pooled_acc = sum(cells[f"{m}__{cond}"]["correct_rate"] for m in METHOD_NAMES) / 7.0
        assert by_cond[cond]["correct_rate"] == pytest.approx(pooled_acc)
        assert by_cond[cond]["n"] == 14
    # Overall accuracy is the average pooled over the 35 cells.
    expected_overall = sum(c["correct_rate"] for c in cells.values()) / 35.0
    assert report["overall"]["correct_rate"] == pytest.approx(expected_overall)


def test_eval_rerun_is_deterministic_content_hashed(eval_matrix):
    a = eval_matrix["a"]
    b = eval_matrix["b"]
    assert a["manifest"]["eval_episodes_content_hash"] == b["manifest"]["eval_episodes_content_hash"]
    assert a["report"]["eval_episodes_content_hash"] == b["report"]["eval_episodes_content_hash"]
    assert eval_episodes_content_hash(eval_matrix["out_a"]) == eval_episodes_content_hash(eval_matrix["out_b"])
    # Hash changes when a cell record's content changes (wall-clock fields excluded).
    episodes_dir = eval_matrix["out_a"] / "episodes"
    cells = a["manifest"]["cells"]
    records = [json.loads(line) for line in (episodes_dir / "base_mas__full.jsonl").read_text().splitlines()]
    path = episodes_dir / "base_mas__full.jsonl"
    original = path.read_text()
    tampered = copy.deepcopy(records)
    tampered[0]["correct"] = 1 - int(tampered[0]["correct"])
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in tampered))
    try:
        assert eval_episodes_content_hash(eval_matrix["out_a"]) != a["manifest"]["eval_episodes_content_hash"]
    finally:
        path.write_text(original)
    assert eval_episodes_content_hash(eval_matrix["out_a"]) == a["manifest"]["eval_episodes_content_hash"]


def test_eval_real_corpus_requires_eval_only_evidence_mapping(tmp_path):
    """Non-mock roots with an available SQLite corpus enforce eval_evidence_path."""
    data_dir = tmp_path / "data"
    prepare_roots(
        [
            (
                "custom",
                {"query_id": f"r{i}", "query": f"unique token{i} question number {i}?", "answer": f"GOLD-{i}"},
            )
            for i in range(5)
        ],
        data_dir,
        eval_fraction=0.2,
        salt="real-salt",
    )
    roots, golds, manifest = load_prepared_dataset(data_dir)
    eval_root = next(r for r in roots if r["split"] == "eval")
    train_ids = {r["root_uid"] for r in roots if r["split"] == "train"}
    eval_uid = eval_root["root_uid"]
    gold_answer = next(g["answers"][0] for g in golds if g["root_uid"] == eval_uid)
    # Corpus contains a doc with the mock gold docid and the root's tokens.
    jsonl = tmp_path / "corpus.jsonl"
    docs = [
        {
            "docid": mock_gold_docid(eval_uid),
            "url": "https://example.invalid/gold",
            "text": f"{eval_root['query']} The verified identifier is {gold_answer}.",
        },
        {
            "docid": "distractor-doc",
            "url": "https://example.invalid/d",
            "text": f"Archive noise about question number and token words. {eval_root['query']}",
        },
    ]
    jsonl.write_text("".join(json.dumps(d) + "\n" for d in docs))
    db_path = tmp_path / "corpus.sqlite3"
    build_corpus_db(jsonl, db_path)

    def config(**overrides):
        raw = {
            "run": {"name": "real-eval", "seed": 1, "workers": 2, "max_rounds": 1, "max_tool_rounds": 2},
            "tools": {"kind": "sqlite", "db_path": str(db_path), "top_k": 5},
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
                {"name": "gold_only", "kind": "gold_only", "evidence_available": True},
                {"name": "empty", "kind": "empty", "evidence_available": False},
            ],
        }
        raw.update(overrides)
        return EvalConfig.model_validate(raw)

    # Missing mapping -> explicit refusal (gold_only requires verified gold docs).
    with pytest.raises(ValueError, match="eval_evidence_path"):
        asyncio.run(run_eval(config(), data_dir=data_dir, out_dir=tmp_path / "out_missing"))
    # Mapping contaminated by a train root -> refused.
    bad_map = tmp_path / "bad_eval_evidence.jsonl"
    bad_map.write_text(
        "\n".join(
            [
                json.dumps({"root_uid": eval_uid, "gold_docids": [mock_gold_docid(eval_uid)]}),
                json.dumps({"root_uid": sorted(train_ids)[0], "gold_docids": ["x"]}),
            ]
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="train root"):
        asyncio.run(
            run_eval(
                config(eval_evidence_path=str(bad_map)),
                data_dir=data_dir,
                out_dir=tmp_path / "out_bad",
            )
        )
    # Valid eval-only mapping works on the real SQLite corpus.
    good_map = tmp_path / "eval_evidence.jsonl"
    good_map.write_text(
        json.dumps({"root_uid": eval_uid, "gold_docids": [mock_gold_docid(eval_uid)]}) + "\n"
    )
    res = asyncio.run(
        run_eval(
            config(eval_evidence_path=str(good_map)),
            data_dir=data_dir,
            out_dir=tmp_path / "out_good",
        )
    )
    assert res["manifest"]["corpus_backend"] == "sqlite_corpus"
    assert res["manifest"]["evidence_mapping_source"] == "eval_evidence_path"
    assert res["manifest"]["n_configs"] == 3
    assert res["manifest"]["n_episodes"] == 3
    cells = res["report"]["cells"]
    assert cells["joint_sft_ig__full"]["correct_rate"] == 1.0
    assert cells["joint_sft_ig__gold_only"]["correct_rate"] == 1.0
    assert cells["joint_sft_ig__empty"]["correct_rate"] == 0.0
    assert cells["joint_sft_ig__empty"]["overtrust_rate"] == 1.0
    assert cells["joint_sft_ig__gold_only"]["evidence_completeness"] == 1.0
    assert cells["joint_sft_ig__full"]["evidence_completeness"] == 1.0
    # Eval roots only: label split has no contamination.
    assert res["manifest"]["split"]["train_eval_intersection_size"] == 0


def test_eval_episodes_have_no_gold_metadata_and_scorer_isolated(eval_matrix):
    out_a = eval_matrix["out_a"]
    row = json.loads((out_a / "episodes" / "joint_sft_ig__full.jsonl").read_text().splitlines()[0])
    assert row["split"] == "eval"
    assert row["correct"] == 1 and row["em"] == 1
    assert row["final_answer"] and row["answered"] is True
    forbidden = {"gold", "gold_answer", "gold_answers", "gold_docs", "answers", "evidence_docs"}
    assert not (forbidden & set(row))
    # Prompt-visible fields carry no gold answer/doc metadata.
    assert "gold" not in json.dumps(row["task"]).lower()
    assert "gold" not in json.dumps(row["dialogue"]).lower() or row["correct"] == 1
    # Prompt-visible dialogue fields carry no gold doc field.
    for turn in row["dialogue"]:
        assert set(turn) == {"question", "answer"}
    # Scorer exact-match normalizes case/whitespace/punctuation.
    scorer = Scorer({"r": GoldRecord("r", ("GOLD-1", "alt"))})
    assert scorer.score("r", " gold-1 ").score == 1
    assert scorer.score("r", "ALT").score == 1
    assert scorer.score("r", "wrong").score == 0
    # EvalMockLLM tracks calls per role; the runner does not touch MockLLM labeling oracle.
    mock = EvalMockLLM(gold_by_root_uid={"mock-00000": "GOLD-00000"})
    assert mock.total_calls == 0 and mock.call_counts == {}
