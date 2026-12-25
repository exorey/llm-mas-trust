"""Frozen split, augmentation guards, BrowseComp-Plus decryption and corpus build."""
from __future__ import annotations

import base64
import json
import sqlite3
from pathlib import Path

import pytest

from mas_labeling import browsecomp
from mas_labeling.browsecomp import (
    CORPUS_EXPECTED,
    QUESTIONS_EXPECTED,
    build_browsecomp_corpus_db,
    decrypt_record,
    fetch_questions,
    load_corpus_manifest,
    load_decrypted_questions_jsonl,
    prepare_browsecomp_dataset,
)
from mas_labeling.corpus import SQLiteCorpus
from mas_labeling.data import (
    BROWSECOMP_CANARY,
    _derive_key,
    decrypt_browsecomp_string,
    extend_prepared_dataset,
    generate_mock_dataset,
    load_prepared_dataset,
    prepare_roots,
)
from mas_labeling.tokenizer import SimpleTokenizer
from mas_labeling.utils import iter_jsonl, sha256_text


def _encrypt(text: str, password: str = BROWSECOMP_CANARY) -> str:
    raw = text.encode("utf-8")
    key = _derive_key(password, len(raw))
    return base64.b64encode(bytes(a ^ b for a, b in zip(raw, key))).decode("ascii")


def _source_rows(n: int = 20):
    return [
        (
            "mock",
            {
                "query_id": f"q{i:03d}",
                "query": f"Question number {i}?",
                "answer": f"ANS-{i}",
                "verified": True,
            },
        )
        for i in range(n)
    ]


# ------------------------------------------------------------------- splitting


def test_prepare_roots_split_is_deterministic_frozen_and_separate(tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    manifest_a = prepare_roots(_source_rows(20), dir_a, eval_fraction=0.2, salt="salt-x")
    manifest_b = prepare_roots(_source_rows(20), dir_b, eval_fraction=0.2, salt="salt-x")
    assert manifest_a == manifest_b
    assert manifest_a["roots_total"] == 20
    assert manifest_a["train_count"] == 16
    assert manifest_a["eval_count"] == 4
    assert manifest_a["salt"] == "salt-x"
    assert manifest_a["eval_fraction"] == 0.2
    train = set(manifest_a["train_root_uids"])
    ev = set(manifest_a["eval_root_uids"])
    assert not (train & ev)
    assert len(train) == 16 and len(ev) == 4
    assert manifest_a["train_hash"] == manifest_a["train_hash"]
    assert manifest_a["eval_hash"] != manifest_a["train_hash"]
    # Different salt changes the split (with high probability for 20 ids).
    manifest_c = prepare_roots(_source_rows(20), tmp_path / "c", eval_fraction=0.2, salt="salt-y")
    assert manifest_c["eval_root_uids"] != manifest_a["eval_root_uids"]

    roots = list(iter_jsonl(dir_a / "roots.jsonl"))
    golds = list(iter_jsonl(dir_a / "gold.jsonl"))
    assert [r["root_uid"] for r in roots] == sorted(r["root_uid"] for r in roots)
    # Public roots have no gold fields at all.
    for row in roots:
        assert set(row) == {"root_uid", "origin_root_id", "provider", "query", "corpus_id", "lineage", "split"}
        assert row["split"] in {"train", "eval"}
        assert row["origin_root_id"] == row["root_uid"]
        assert row["lineage"] == []
    assert {g["root_uid"]: g["answers"] for g in golds}["q000"] == ["ANS-0"]
    assert manifest_a["roots_file_sha256"] == sha256_text((dir_a / "roots.jsonl").read_text())
    assert manifest_a["gold_file_sha256"] == sha256_text((dir_a / "gold.jsonl").read_text())
    # load_prepared_dataset round-trips and enforces the manifest.
    loaded_roots, loaded_golds, loaded_manifest = load_prepared_dataset(dir_a)
    assert loaded_manifest == manifest_a
    assert {r["root_uid"] for r in loaded_roots if r["split"] == "train"} == train
    assert {g["root_uid"] for g in loaded_golds} == train | ev


def test_prepare_roots_rejects_invalid_and_contaminated_sources(tmp_path):
    with pytest.raises(ValueError, match="duplicate root_uid"):
        prepare_roots(
            [
                ("mock", {"query_id": "q1", "query": "A?", "answer": "x"}),
                ("mock", {"query_id": "q1", "query": "B?", "answer": "y"}),
            ],
            tmp_path / "dup_uid",
        )
    with pytest.raises(ValueError, match="duplicate root query"):
        prepare_roots(
            [
                ("mock", {"query_id": "q1", "query": "Same   question?", "answer": "x"}),
                ("mock", {"query_id": "q2", "query": "same question?", "answer": "y"}),
            ],
            tmp_path / "dup_q",
        )
    with pytest.raises(ValueError, match="without query"):
        prepare_roots([("mock", {"query_id": "q1", "query": "  ", "answer": "x"})], tmp_path / "noq")
    with pytest.raises(ValueError, match="without a verifiable gold answer"):
        prepare_roots([("mock", {"query_id": "q1", "query": "Q?", "answers": []})], tmp_path / "noa")
    with pytest.raises(ValueError, match="unknown origin_root_id"):
        prepare_roots(
            [("mock", {"root_uid": "child", "origin_root_id": "missing", "query": "Q?", "answer": "x"})],
            tmp_path / "origin",
        )

    # An augmentation pointing at an eval origin is refused outright.
    base = tmp_path / "base"
    manifest = prepare_roots(_source_rows(20), base, eval_fraction=0.2, salt="salt-x")
    eval_origin = sorted(manifest["eval_root_uids"])[0]
    with pytest.raises(ValueError, match="augmentation of eval origin"):
        prepare_roots(
            [
                *_source_rows(20),
                (
                    "mock",
                    {
                        "root_uid": "child-of-eval",
                        "origin_root_id": eval_origin,
                        "query": "A brand new question?",
                        "answer": "x",
                    },
                ),
            ],
            tmp_path / "bad_aug",
            eval_fraction=0.2,
            salt="salt-x",
        )


def test_load_prepared_dataset_detects_tampering_and_leaks(tmp_path):
    data_dir = tmp_path / "data"
    prepare_roots(_source_rows(5), data_dir, eval_fraction=0.2, salt="s")
    # Byte-level roots mutation -> hash mismatch.
    original = (data_dir / "roots.jsonl").read_text()
    (data_dir / "roots.jsonl").write_text(original.replace("Question number 0?", "Question number 0!"))
    with pytest.raises(ValueError, match="roots.jsonl hash"):
        load_prepared_dataset(data_dir)
    (data_dir / "roots.jsonl").write_text(original)
    # Gold tamper -> gold hash mismatch.
    gold_original = (data_dir / "gold.jsonl").read_text()
    (data_dir / "gold.jsonl").write_text(gold_original.replace("ANS-0", "TAMPERED"))
    with pytest.raises(ValueError, match="gold.jsonl hash"):
        load_prepared_dataset(data_dir)
    (data_dir / "gold.jsonl").write_text(gold_original)
    # Even with matching hashes, a gold field in the public roots is refused.
    rows = list(iter_jsonl(data_dir / "roots.jsonl"))
    rows[0]["answer"] = "LEAK"
    tampered = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    (data_dir / "roots.jsonl").write_text(tampered)
    manifest = json.loads((data_dir / "split_manifest.json").read_text())
    manifest["roots_file_sha256"] = sha256_text(tampered)
    (data_dir / "split_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="leaks gold field"):
        load_prepared_dataset(data_dir)
    # Missing files.
    with pytest.raises(FileNotFoundError):
        load_prepared_dataset(tmp_path / "nope")


def test_extend_prepared_dataset_augmentation_guards(tmp_path):
    data_dir = tmp_path / "data"
    manifest0 = prepare_roots(_source_rows(20), data_dir, eval_fraction=0.2, salt="salt-x")
    eval_origin = sorted(manifest0["eval_root_uids"])[0]
    train_origin = sorted(manifest0["train_root_uids"])[0]

    def aug(uid: str, origin: str, query: str, *, verified: bool = True):
        row = {"root_uid": uid, "origin_root_id": origin, "query": query, "answer": "AUG-ANS"}
        if verified:
            row["verified"] = True
        return ("verified_qa", row)

    # Requires explicit verified=true.
    with pytest.raises(ValueError, match="verified=true"):
        extend_prepared_dataset(data_dir, [aug("aug-0", train_origin, "New question A?", verified=False)])
    # Unknown origin.
    with pytest.raises(ValueError, match="unknown origin_root_id"):
        extend_prepared_dataset(data_dir, [aug("aug-0", "missing", "New question A?")])
    # Eval origin refused.
    with pytest.raises(ValueError, match="derives from eval origin"):
        extend_prepared_dataset(data_dir, [aug("aug-0", eval_origin, "New question A?")])
    # Reusing an existing (origin) root UID and duplicate queries are refused.
    with pytest.raises(ValueError, match="duplicate root_uid"):
        extend_prepared_dataset(data_dir, [aug(train_origin, train_origin, "New question A?")])
    with pytest.raises(ValueError, match="duplicate root query"):
        extend_prepared_dataset(data_dir, [aug("aug-0", train_origin, "Question number 0?")])
    manifest1 = extend_prepared_dataset(data_dir, [aug("aug-0", train_origin, "A genuinely new question?")])
    assert manifest1["roots_total"] == 21 and manifest1["train_count"] == 17 and manifest1["eval_count"] == 4
    assert manifest1["augmented_count"] == 1
    assert manifest1["eval_hash"] == manifest0["eval_hash"]  # eval split untouched
    assert set(manifest0["train_root_uids"]) < set(manifest1["train_root_uids"])
    roots, golds, _ = load_prepared_dataset(data_dir)
    added = next(r for r in roots if r["root_uid"] == "aug-0")
    assert added["split"] == "train"
    assert added["origin_root_id"] == train_origin
    assert added["lineage"] == [train_origin]
    assert {g["root_uid"]: g["answers"] for g in golds}["aug-0"] == ["AUG-ANS"]
    # Duplicate uid on a second call is refused.
    with pytest.raises(ValueError, match="duplicate root_uid"):
        extend_prepared_dataset(data_dir, [aug("aug-0", train_origin, "Yet another new question?")])
    # No rows is a no-op returning the current manifest.
    assert extend_prepared_dataset(data_dir, []) == manifest1


# ------------------------------------------------------------ BrowseComp-Plus


def test_browsecomp_decrypt_roundtrip_and_record_skip():
    encrypted = _encrypt("Who wrote Hamlet?")
    assert decrypt_browsecomp_string(encrypted, BROWSECOMP_CANARY) == "Who wrote Hamlet?"
    record = {"query_id": "42", "query": _encrypt("Q?"), "answer": _encrypt("A"), "nested": [_encrypt("N")]}
    decrypted = decrypt_record(record)
    assert decrypted == {"query_id": "42", "query": "Q?", "answer": "A", "nested": ["N"]}
    # 42 must NOT be decrypted when it is the query_id.
    assert decrypt_record({"query_id": _encrypt("id")}) == {"query_id": _encrypt("id")}
    assert decrypt_record(123) == 123


def test_load_decrypted_questions_and_local_prepare(tmp_path):
    questions_path = tmp_path / "questions.jsonl"
    rows = [
        {"query_id": f"q{i}", "query": f"Decrypted question {i}?", "answer": f"ANS-{i}"}
        for i in range(10)
    ]
    questions_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert len(load_decrypted_questions_jsonl(questions_path, limit=3)) == 3
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"query_id": "q1", "query": "", "answer": "A"}) + "\n")
    with pytest.raises(ValueError, match="malformed decrypted question row"):
        load_decrypted_questions_jsonl(bad)

    out = tmp_path / "bc"
    manifest = prepare_browsecomp_dataset(
        out, eval_fraction=0.2, salt="bc-salt", questions_jsonl=questions_path
    )
    assert manifest["roots_total"] == 10
    assert manifest["train_count"] == 8 and manifest["eval_count"] == 2
    assert manifest["source"]["provider"] == "browsecomp_plus"
    assert manifest["source"]["repo"] == "Tevatron/browsecomp-plus"
    assert manifest["source"]["revision"] == browsecomp.QUESTIONS_REVISION
    assert manifest["source"]["limit"] is None
    roots, golds, loaded = load_prepared_dataset(out)
    assert loaded["roots_total"] == 10
    assert all(r["provider"] == "browsecomp_plus" for r in roots)
    assert all(r["corpus_id"] == "browsecomp-plus-corpus" for r in roots)
    assert {g["root_uid"]: g["answers"] for g in golds}["q0"] == ["ANS-0"]


def test_fetch_questions_serves_private_cache_without_network(tmp_path):
    cache = tmp_path / "private_questions.jsonl"
    rows = [{"query_id": f"q{i}", "query": f"Q{i}?", "answer": f"A{i}"} for i in range(4)]
    cache.write_text("".join(json.dumps(r) + "\n" for r in rows))
    # No network / HF access happens when the private decrypted cache exists.
    got = fetch_questions(cache, limit=2)
    assert got == rows[:2]
    # A non-existent cache would require huggingface_hub + network; patch _hf_fs
    # to make the failure deterministic and assert the pinned pattern is used.
    calls = {}

    class FakeFS:
        def glob(self, pattern):
            calls["pattern"] = pattern
            return []

    original = browsecomp._hf_fs
    browsecomp._hf_fs = lambda token=None: FakeFS()
    try:
        with pytest.raises(FileNotFoundError, match="no question parquet files"):
            fetch_questions(tmp_path / "missing_cache.jsonl")
    finally:
        browsecomp._hf_fs = original
    assert calls["pattern"] == (
        f"datasets/{browsecomp.QUESTIONS_REPO}@{browsecomp.QUESTIONS_REVISION}/data/test-*.parquet"
    )
    assert QUESTIONS_EXPECTED == 830


def _write_parquet(path: Path, rows: list[dict]) -> None:
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    table = pyarrow.Table.from_pydict(
        {
            "docid": [r["docid"] for r in rows],
            "text": [r["text"] for r in rows],
            "url": [r["url"] for r in rows],
        }
    )
    pq.write_table(table, path)


def test_build_browsecomp_corpus_from_local_parquet(tmp_path):
    parquet_dir = tmp_path / "parquet"
    parquet_dir.mkdir()
    rows = [
        {
            "docid": f"doc-{i}",
            "text": f"Document {i} discusses topic alpha{i} and the unique token zeta{i}.",
            "url": f"https://example.invalid/{i}",
        }
        for i in range(6)
    ]
    _write_parquet(parquet_dir / "part-0.parquet", rows[:3])
    _write_parquet(parquet_dir / "part-1.parquet", rows[3:])
    db_path = tmp_path / "corpus.sqlite3"
    result = build_browsecomp_corpus_db(
        db_path, local_parquet_dir=parquet_dir, limit=5, batch_size=2, revision="rev-test"
    )
    assert result["documents"] == 5
    manifest = load_corpus_manifest(db_path)
    assert manifest is not None
    assert manifest["documents"] == 5
    assert manifest["source"]["revision"] == "rev-test"
    assert manifest["source"]["limit"] == 5
    assert manifest["source"]["local_parquet_dir"] == str(parquet_dir)
    assert manifest["corpus_version"] == result["corpus_version"]
    assert "not obfuscated upstream" in manifest["notes"]
    assert manifest["source"]["repo"] == "Tevatron/browsecomp-plus-corpus"
    corpus = SQLiteCorpus(db_path, version=result["corpus_version"])
    try:
        hits = corpus.search("zeta3", top_k=3)
        assert [h.docid for h in hits] == ["doc-3"]
        assert "zeta3" in hits[0].snippet
        assert corpus.read("doc-4").found is True
        assert corpus.version == result["corpus_version"]
    finally:
        corpus.close()
    # Unbounded local build asserts the published corpus size and therefore
    # refuses a partial fixture rather than silently accepting it.
    with pytest.raises(RuntimeError, match=f"expected {CORPUS_EXPECTED} corpus documents"):
        build_browsecomp_corpus_db(tmp_path / "full.sqlite3", local_parquet_dir=parquet_dir)
    # Empty parquet directory is an error.
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no parquet files"):
        build_browsecomp_corpus_db(tmp_path / "empty.sqlite3", local_parquet_dir=empty)


def test_mock_dataset_generation(tmp_path):
    manifest = generate_mock_dataset(tmp_path / "mock", n_roots=10, salt="s", make_corpus=True)
    assert manifest["roots_total"] == 10 and manifest["train_count"] == 8 and manifest["eval_count"] == 2
    roots, golds, _ = load_prepared_dataset(tmp_path / "mock")
    assert len(roots) == 10 and len(golds) == 10
    corpus_lines = (tmp_path / "mock" / "corpus.jsonl").read_text().splitlines()
    assert len(corpus_lines) == 10
    # Deterministic IDs and fixed synthetic tokenizer sanity.
    assert SimpleTokenizer().count("GOLD-00001") >= 2


def test_browsecomp_fn_uses_expected_corpus_constants():
    assert browsecomp.CORPUS_EXPECTED == 100_195
    assert browsecomp.CORPUS_REPO == "Tevatron/browsecomp-plus-corpus"
    assert browsecomp.QUESTIONS_REVISION == "144cff8e35b5eaef7e526346aa60774a9deb941f"
    assert browsecomp.CORPUS_REVISION == "b27b02bc3e45511b8b82a13e6f90ce761df726f6"
