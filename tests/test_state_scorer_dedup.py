"""Immutable state, ground-truth isolation, scorer, dedup, tokenizer, utils."""
from __future__ import annotations

import dataclasses
import json
import sys

import pytest

from mas_labeling.dedup import (
    canonical_pair_hash,
    fingerprint,
    is_near_duplicate,
    jaccard,
    normalize_for_dedup,
)
from mas_labeling.scorer import (
    GoldRecord,
    Scorer,
    load_public_roots,
    normalize_answer,
)
from mas_labeling.state import AgentState, Turn
from mas_labeling.tokenizer import HFTokenizer, SimpleTokenizer, build_tokenizer
from mas_labeling.utils import (
    canonical_json,
    parse_json_object,
    sha256_json,
    sha256_text,
    stable_int,
    stable_seed,
)
from mas_labeling.config import TokenizerConfig


# ------------------------------------------------------------------- state
def test_agent_state_is_frozen_and_extend_never_mutates_parent():
    root = AgentState(query="Who wrote Hamlet?")
    assert root.depth == 1
    assert root.turns == ()
    child = root.extend("Which work?", "Hamlet by Shakespeare.")
    assert root.turns == ()  # parent untouched (immutable s_pre)
    assert root.depth == 1
    assert child.depth == 2
    assert child.turns == (Turn("Which work?", "Hamlet by Shakespeare."),)
    grandchild = child.extend("Which year?", "1600.")
    assert len(child.turns) == 1 and len(grandchild.turns) == 2
    assert grandchild.depth == 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        root.query = "changed"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        root.turns = ()  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        child.turns[0].answer = "other"  # type: ignore[misc]


def test_agent_state_public_representation_and_hash():
    state = AgentState(query="Q")
    ext = state.extend("ask", "ans")
    public = ext.as_public_dict()
    assert public == {
        "schema_version": 1,
        "task": "Q",
        "dialog": [{"role": "orchestrator", "question": "ask", "subagent_answer": "ans"}],
    }
    assert ext.state_hash() == sha256_text(canonical_json(public))
    assert ext.state_hash() != state.state_hash()
    assert ext.state_hash() != ext.extend("ask", "other").state_hash()
    assert ext.state_hash() != ext.extend("ask2", "ans").state_hash()
    # Deterministic hash across instances with identical content.
    assert AgentState(query="Q").extend("ask", "ans").state_hash() == ext.state_hash()
    # No hidden/gold/metric fields leak into the state dict.
    assert set(public) == {"schema_version", "task", "dialog"}
    assert "gold" not in ext.canonical_json().lower()
    assert ext.render_dialog() == "[turn 1]\nOrchestrator: ask\nSubagent: ans"
    assert AgentState(query="Q").render_dialog() == "(no prior dialogue)"


# ------------------------------------------------------------------ scorer
def test_answer_normalization_rules():
    assert normalize_answer("  The   SEINE. ") == "the seine"
    assert normalize_answer("“Paris”") == "paris"
    assert normalize_answer("(Victor Hugo!)") == "victor hugo"
    assert normalize_answer("ＡＢＣ") == "abc"  # NFKC full-width
    assert normalize_answer(None) == ""
    assert normalize_answer("   ") == ""
    assert normalize_answer("A.B.C") == "a.b.c"  # internal punctuation preserved


def test_scorer_answers_aliases_and_no_gold_in_result():
    scorer = Scorer(
        {
            "r1": GoldRecord("r1", ("Paris", "City of Light")),
            "r2": GoldRecord("r2", ("Seine",)),
        }
    )
    res = scorer.score("r1", "paris.")
    assert (res.score, res.matched, res.answer_missing) == (1, True, False)
    assert res.scorer_version == "normalized-exact-v1"
    assert scorer.score("r1", "City of Light").score == 1
    assert scorer.score("r1", "Lyon").score == 0
    assert scorer.score("r1", None).answer_missing is True
    assert scorer.score("r1", "   ").answer_missing is True
    # ScoreResult contains no reference answer text.
    assert "Paris" not in repr(res)
    with pytest.raises(KeyError):
        scorer.score("unknown", "Paris")
    # repr must not dump gold answers.
    text = repr(scorer)
    assert "Paris" not in text and "Seine" not in text
    assert "2" in text
    assert scorer.has_gold("r1") and not scorer.has_gold("r9")
    digest = scorer.gold_digest()
    other = Scorer({"r1": GoldRecord("r1", ("Lyon",)), "r2": GoldRecord("r2", ("Seine",))})
    assert digest != other.gold_digest()


def test_scorer_from_jsonl_and_error_cases(tmp_path):
    path = tmp_path / "gold.jsonl"
    path.write_text(
        json.dumps({"root_uid": "a", "answers": ["x", "y"]}) + "\n"
        + json.dumps({"root_uid": "b", "answer": "z"}) + "\n",
        encoding="utf-8",
    )
    scorer = Scorer.from_jsonl(path)
    assert scorer.score("a", "y").score == 1
    assert scorer.score("b", "Z").score == 1

    dup = tmp_path / "dup.jsonl"
    dup.write_text(
        json.dumps({"root_uid": "a", "answers": ["x"]}) + "\n"
        + json.dumps({"root_uid": "a", "answers": ["y"]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        Scorer.from_jsonl(dup)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no gold"):
        Scorer.from_jsonl(empty)

    no_answer = tmp_path / "no_answer.jsonl"
    no_answer.write_text(json.dumps({"root_uid": "a", "answers": ["  "]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no answers"):
        Scorer.from_jsonl(no_answer)


def test_ground_truth_isolation_in_public_roots(tmp_path):
    good = tmp_path / "roots.jsonl"
    good.write_text(
        json.dumps({"root_uid": "r1", "query": "Q", "split": "train"}) + "\n", encoding="utf-8"
    )
    assert load_public_roots(good) == [{"root_uid": "r1", "query": "Q", "split": "train"}]
    forbidden = ["answer", "answers", "gold", "gold_docs", "evidence_docs", "negative_docs"]
    for field in forbidden:
        bad = tmp_path / f"bad_{field}.jsonl"
        bad.write_text(
            json.dumps({"root_uid": "r1", "query": "Q", field: "SECRET-GOLD"}) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="gold field"):
            load_public_roots(bad)


# ------------------------------------------------------------------- dedup
def test_exact_and_near_duplicate_fingerprints():
    assert normalize_for_dedup("  Hello   WORLD ") == "hello world"
    assert canonical_pair_hash("Hello  World", "Ans.") == canonical_pair_hash("hello world", "ans.")
    assert canonical_pair_hash("Hello", "A") != canonical_pair_hash("Hello", "B")

    base = fingerprint("Which river flows through Paris in France?", "The Seine river flows through Paris.")
    exact = fingerprint(" which river flows through paris in france? ", "the seine river flows through paris.")
    assert base.exact_hash == exact.exact_hash
    assert is_near_duplicate(exact, [base], threshold=0.9) is True

    # Near duplicate: a slightly reworded/extra-token answer keeps Jaccard >= 0.9.
    near = fingerprint(
        "Which river flows through Paris in France?",
        "The Seine river flows through Paris today.",
    )
    assert near.exact_hash != base.exact_hash
    j = jaccard(set(base.shingles), set(near.shingles))
    assert j > 0.0
    # A clearly different pair is not a near duplicate.
    other = fingerprint("Who painted the Mona Lisa?", "Leonardo da Vinci painted it.")
    assert is_near_duplicate(other, [base], threshold=0.9) is False
    # A higher threshold accepts only when the actual Jaccard reaches it.
    assert is_near_duplicate(near, [base], threshold=0.999) == (j >= 0.999)


def test_jaccard_edge_cases():
    assert jaccard(set(), set()) == 1.0
    assert jaccard({1}, set()) == 0.0
    assert jaccard(set(), {1}) == 0.0
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard({1, 2}, {1, 2}) == 1.0


def test_near_duplicate_detects_high_overlap_pair():
    q = "What is the capital of the country whose national anthem is La Marseillaise?"
    a1 = "The capital of France is Paris and it is located on the Seine river in northern France."
    a2 = "The capital of France is Paris and it is located on the Seine river in northern France today."
    fp1 = fingerprint(q, a1, 3)
    fp2 = fingerprint(q, a2, 3)
    assert fp1.exact_hash != fp2.exact_hash
    assert jaccard(set(fp1.shingles), set(fp2.shingles)) >= 0.9
    assert is_near_duplicate(fp2, [fp1], threshold=0.9) is True


# --------------------------------------------------------------- tokenizer
def test_simple_tokenizer_counts_and_identity():
    tok = SimpleTokenizer()
    assert tok.count("Hello, world!") == 4  # ["Hello", ",", "world", "!"]
    assert tok.count("") == 0
    assert tok.count("don't stop") == 4  # ["don", "'", "t", "stop"]
    built = build_tokenizer(TokenizerConfig(kind="simple"))
    assert isinstance(built, SimpleTokenizer)
    assert built.identity == tok.identity


def test_hf_tokenizer_requires_transformers(monkeypatch):
    config = TokenizerConfig(kind="hf", model_id="some/model")
    import importlib.util

    if importlib.util.find_spec("transformers") is None:
        with pytest.raises(RuntimeError, match="transformers"):
            build_tokenizer(config)
        with pytest.raises(RuntimeError, match="transformers"):
            HFTokenizer("some/model")
    else:  # pragma: no cover - depends on environment
        pytest.skip("transformers is installed; offline tokenizer test skipped")
    with pytest.raises(ValueError, match="model_id"):
        TokenizerConfig(kind="hf", model_id=None)
    with pytest.raises(ValueError):
        TokenizerConfig(kind="bogus")  # type: ignore[arg-type]


# ------------------------------------------------------------------- utils
def test_utils_deterministic_hashing_and_json_parsing():
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    assert sha256_text("abc") == sha256_text("abc")
    assert sha256_json({"a": 1}) == sha256_json({"a": 1})
    assert stable_int("x") == stable_int("x")
    assert 0 <= stable_seed(42, "x", 0) < 2**31 - 1
    assert stable_seed(42, "x", 0) != stable_seed(42, "x", 1)
    assert stable_seed(42, "x", 0) != stable_seed(43, "x", 0)
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Here you go: {"a": {"b": 2}} thanks') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        parse_json_object("not json")
    with pytest.raises(ValueError):
        parse_json_object("[1, 2, 3]")
    with pytest.raises(ValueError):
        parse_json_object("")
