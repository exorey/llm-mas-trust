from __future__ import annotations

import json

import pytest

from mas_labeling.corpus import (
    CorpusBuilder,
    SQLiteCorpus,
    build_corpus_db,
    write_corpus_jsonl,
)

DOCS = [
    {
        "docid": "d1",
        "url": "https://example.invalid/1",
        "text": "The Apollo 11 mission landed on the Moon in 1969. Neil Armstrong commanded it."},
    {
        "docid": "d2",
        "url": "https://example.invalid/2",
        "text": "Apollo 13 suffered an oxygen tank explosion and returned safely to Earth."},
    {
        "docid": "d3",
        "url": "https://example.invalid/3",
        "text": "Marie Curie won Nobel Prizes in physics and chemistry."},
]


def test_build_corpus_db_dedups_docids_and_reports(tmp_path):
    jsonl = tmp_path / "corpus.jsonl"
    write_corpus_jsonl(jsonl, DOCS + [{"docid": "d1", "url": "", "text": "duplicate ignored"}])
    info = build_corpus_db(jsonl, tmp_path / "c.sqlite3", batch_size=1)
    assert info["documents"] == 3
    assert info["size_bytes"] > 0
    corpus = SQLiteCorpus(info["db_path"])
    try:
        assert corpus.docids() == ["d1", "d2", "d3"]
        assert corpus.text_by_docid("d1").startswith("The Apollo 11")
        assert corpus.text_by_docid("missing") is None
    finally:
        corpus.close()


def test_builder_duplicate_docid_is_ignored(tmp_path):
    builder = CorpusBuilder(tmp_path / "b.sqlite3", batch_size=10)
    builder.add("x", "first version about moon", "u1")
    builder.add("x", "second version about mars", "u2")
    builder.add("y", "another moon document", "u3")
    result = builder.finish()
    assert result["documents"] == 2
    corpus = SQLiteCorpus(tmp_path / "b.sqlite3")
    try:
        assert corpus.text_by_docid("x") == "first version about moon"
        assert corpus.texts_by_docids({"x", "y"}) == [
            ("x", "first version about moon"),
            ("y", "another moon document"),
        ]
    finally:
        corpus.close()


def test_corpus_connection_is_read_only_and_serializable(tmp_path):
    jsonl = tmp_path / "corpus.jsonl"
    write_corpus_jsonl(jsonl, DOCS)
    db_path = tmp_path / "corpus.sqlite3"
    build_corpus_db(jsonl, db_path)
    corpus = SQLiteCorpus(db_path)
    try:
        with pytest.raises(Exception):
            corpus._conn.execute("INSERT INTO docs(docid, text) VALUES ('x', 'y')")
        obs = {"ok": True, "results": []}
        assert json.loads(json.dumps(obs)) == obs
    finally:
        corpus.close()
