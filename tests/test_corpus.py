"""SQLite FTS5 fixed corpus: builder, search/read, execute_tool observation shapes."""
from __future__ import annotations

import json

import pytest

from mas_labeling.config import ToolsConfig
from mas_labeling.corpus import (
    CorpusBuilder,
    SQLiteCorpus,
    build_corpus_db,
    execute_tool,
    write_corpus_jsonl,
)

DOCS = [
    {
        "docid": "d1",
        "url": "https://example.invalid/1",
        "text": "The Apollo 11 mission landed on the Moon in 1969. Neil Armstrong commanded it.",
    },
    {
        "docid": "d2",
        "url": "https://example.invalid/2",
        "text": "Apollo 13 suffered an oxygen tank explosion and returned safely to Earth.",
    },
    {
        "docid": "d3",
        "url": "https://example.invalid/3",
        "text": "Marie Curie won Nobel Prizes in physics and chemistry.",
    },
]


@pytest.fixture()
def corpus_env(tmp_path):
    jsonl = tmp_path / "corpus.jsonl"
    write_corpus_jsonl(jsonl, DOCS)
    db_path = tmp_path / "corpus.sqlite3"
    info = build_corpus_db(jsonl, db_path, batch_size=2)
    corpus = SQLiteCorpus(db_path)
    try:
        yield corpus, db_path, info
    finally:
        corpus.close()


def test_build_corpus_db_dedups_docids_and_reports(tmp_path):
    jsonl = tmp_path / "corpus.jsonl"
    write_corpus_jsonl(jsonl, DOCS + [{"docid": "d1", "url": "", "text": "duplicate ignored"}])
    info = build_corpus_db(jsonl, tmp_path / "c.sqlite3", batch_size=1)
    assert info["documents"] == 3
    assert info["size_bytes"] > 0
    corpus = SQLiteCorpus(info["db_path"])
    try:
        assert corpus.read("d1").text.startswith("The Apollo 11")
        assert corpus.read("missing").found is False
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
        assert corpus.read("x").text == "first version about moon"
        assert corpus.read("x").url == "u1"
    finally:
        corpus.close()


def test_search_ranks_hits_and_respects_top_k(corpus_env):
    corpus, _, _ = corpus_env
    hits = corpus.search("Apollo Moon mission", top_k=2)
    assert 1 <= len(hits) <= 2
    assert hits[0].docid in {"d1", "d2"}
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    assert all(isinstance(h.score, float) and h.snippet for h in hits)
    # A unique term narrows to one doc, and docid order breaks bm25 ties.
    assert [h.docid for h in corpus.search("Curie chemistry", top_k=5)] == ["d3"]
    assert {h.docid for h in corpus.search("Apollo", top_k=5)} == {"d1", "d2"}
    # No alphanumeric terms, or no matching terms, returns empty.
    assert corpus.search("!!!") == []
    assert corpus.search("nonexistenttermzzz") == []
    # top_k below 1 is clamped to at least one result.
    assert len(corpus.search("Apollo", top_k=0)) == 1


def test_read_windows_and_url(corpus_env):
    corpus, _, _ = corpus_env
    result = corpus.read("d1", offset=4, limit=6)
    assert result.found is True
    assert result.docid == "d1"
    assert result.offset == 4 and result.limit == 6
    assert result.text == "Apollo"[:6]  # characters [4:10] of "The Apollo 11 ..."
    assert result.total_chars == len(DOCS[0]["text"])
    assert result.url == "https://example.invalid/1"
    # Negative offset clamps to 0; non-positive limit clamps to 1; window past end is empty.
    result0 = corpus.read("d1", offset=-5, limit=0)
    assert result0.offset == 0 and result0.limit == 1 and len(result0.text) == 1
    tail = corpus.read("d3", offset=10000, limit=100)
    assert tail.found is True and tail.text == ""
    assert corpus.read("zzz").found is False


def test_execute_tool_search_and_read_observation_contract(corpus_env):
    corpus, _, _ = corpus_env
    cfg = ToolsConfig(kind="sqlite", db_path=str(corpus.db_path), top_k=2, snippet_chars=100, read_chars=200)
    obs = execute_tool(corpus, cfg, "search", {"query": "Apollo", "top_k": 99})
    assert obs["ok"] is True and obs["action"] == "search"
    assert obs["top_k"] == 2 and len(obs["results"]) <= 2
    for item in obs["results"]:
        assert set(item) == {"rank", "docid", "score", "snippet"}
        assert len(item["snippet"]) <= cfg.snippet_chars
        assert isinstance(item["score"], float)
    read_obs = execute_tool(corpus, cfg, "read", {"docid": "d1", "offset": 0, "limit": 9999})
    assert read_obs["ok"] is True and read_obs["action"] == "read"
    assert read_obs["limit"] == cfg.read_chars  # clamped to read_chars
    assert read_obs["total_chars"] == len(DOCS[0]["text"])
    assert read_obs["text"].startswith("The Apollo 11")
    assert read_obs["url"] == "https://example.invalid/1"
    # Missing doc / empty payloads / unknown action return agent-safe errors, never raise.
    assert execute_tool(corpus, cfg, "read", {"docid": "nope"})["ok"] is False
    assert execute_tool(corpus, cfg, "search", {"query": "   "}) == {
        "ok": False,
        "error": "search query is empty",
    }
    assert execute_tool(corpus, cfg, "read", {}) == {"ok": False, "error": "read docid is empty"}
    unknown = execute_tool(corpus, cfg, "delete", {})
    assert unknown["ok"] is False and "unknown tool action" in unknown["error"]
    assert execute_tool(None, cfg, "search", {"query": "x"}) == {
        "ok": False,
        "error": "search tool is disabled",
    }
    assert execute_tool(None, cfg, "read", {"docid": "d1"}) == {
        "ok": False,
        "error": "read tool is disabled",
    }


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
