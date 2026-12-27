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


def test_tools_config_validation_and_derived_limits():
    cfg = ToolsConfig(kind="none", top_k=5)
    assert cfg.agent_max_top_k == 5
    assert cfg.effective_fanout_top_k == 32
    cfg = ToolsConfig(kind="none", top_k=3, max_top_k=7, fanout_top_k=32)
    assert cfg.agent_max_top_k == 7
    assert cfg.effective_fanout_top_k == 7
    cfg = ToolsConfig(kind="none", top_k=3, max_top_k=64, fanout_top_k=12)
    assert cfg.effective_fanout_top_k == 12
    # Defaults preserve the historical hardcoded behavior.
    defaults = ToolsConfig(kind="none")
    assert (defaults.top_k, defaults.snippet_chars, defaults.read_chars) == (5, 700, 2400)
    assert defaults.min_read_chars == 100
    assert defaults.max_tool_rounds == 4 and defaults.finalize_grace_steps == 3
    assert defaults.flat_score_fanout is False and defaults.read_zero_offset_tail_chars == 0

    bad_kwargs = [
        {"max_top_k": 2, "top_k": 5},
        {"max_top_k": 0},
        {"snippet_chars": 0},
        {"snippet_tokens": 0},
        {"min_read_chars": 0},
        {"min_read_chars": 30, "read_chars": 20},
        {"max_search_terms": 0},
        {"finalize_grace_steps": 0},
        {"max_tool_rounds": -1},
        {"fanout_top_k": 0},
        {"flat_score_window": 0},
        {"flat_score_epsilon": -0.1},
        {"read_zero_offset_tail_chars": -1},
    ]
    for kwargs in bad_kwargs:
        with pytest.raises(Exception):
            ToolsConfig(kind="none", **kwargs)


def test_execute_tool_respects_max_top_k_and_min_read_chars(corpus_env):
    corpus, _, _ = corpus_env
    cfg = ToolsConfig(
        kind="sqlite",
        db_path=str(corpus.db_path),
        top_k=1,
        max_top_k=2,
        read_chars=50,
        min_read_chars=20,
        snippet_chars=500,
    )
    obs = execute_tool(corpus, cfg, "search", {"query": "Apollo", "top_k": 99})
    assert obs["top_k"] == 2 and len(obs["results"]) == 2
    assert "fanout_expanded" not in obs
    obs_default = execute_tool(corpus, cfg, "search", {"query": "Apollo"})
    assert obs_default["top_k"] == 1 and len(obs_default["results"]) == 1

    read_clamped_high = execute_tool(
        corpus, cfg, "read", {"docid": "d1", "offset": 0, "limit": 9999}
    )
    assert read_clamped_high["limit"] == 50
    assert len(read_clamped_high["text"]) == 50
    assert "tail_chars" not in read_clamped_high
    read_clamped_low = execute_tool(
        corpus, cfg, "read", {"docid": "d1", "offset": 0, "limit": 1}
    )
    assert read_clamped_low["limit"] == 20
    assert read_clamped_low["text"] == DOCS[0]["text"][:20]
    read_default = execute_tool(corpus, cfg, "read", {"docid": "d1"})
    assert read_default["limit"] == 50


def test_search_snippet_tokens_and_max_search_terms(tmp_path):
    docs = [
        {
            "docid": "long",
            "url": "",
            "text": "alpha beta gamma delta epsilon zeta eta theta iota kappa needle "
            "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega",
        },
        {"docid": "curve", "url": "", "text": "Marie Curie won Nobel Prizes."},
    ]
    jsonl = tmp_path / "c.jsonl"
    write_corpus_jsonl(jsonl, docs)
    db_path = tmp_path / "c.sqlite3"
    build_corpus_db(jsonl, db_path)
    corpus = SQLiteCorpus(db_path)
    try:
        small = corpus.search("needle", top_k=1, snippet_tokens=1)[0]
        large = corpus.search("needle", top_k=1, snippet_tokens=20)[0]
        assert small.docid == large.docid == "long"
        assert len(small.snippet) < len(large.snippet)

        # execute_tool threads snippet_tokens / snippet_chars through.
        cfg_small = ToolsConfig(
            kind="sqlite",
            db_path=str(db_path),
            snippet_chars=10_000,
            snippet_tokens=1,
        )
        obs_small = execute_tool(corpus, cfg_small, "search", {"query": "needle"})
        cfg_large = ToolsConfig(
            kind="sqlite",
            db_path=str(db_path),
            snippet_chars=10_000,
            snippet_tokens=20,
        )
        obs_large = execute_tool(corpus, cfg_large, "search", {"query": "needle"})
        assert len(obs_small["results"][0]["snippet"]) < len(
            obs_large["results"][0]["snippet"]
        )

        # max_search_terms truncates the OR query terms in order.
        both = execute_tool(
            corpus,
            ToolsConfig(kind="sqlite", db_path=str(db_path), max_search_terms=24),
            "search",
            {"query": "curie needle", "top_k": 5},
        )
        assert {row["docid"] for row in both["results"]} == {"long", "curve"}
        first_only = execute_tool(
            corpus,
            ToolsConfig(kind="sqlite", db_path=str(db_path), max_search_terms=1),
            "search",
            {"query": "curie needle", "top_k": 5},
        )
        assert [row["docid"] for row in first_only["results"]] == ["curve"]
    finally:
        corpus.close()


def test_read_zero_offset_tail_window(corpus_env):
    corpus, _, _ = corpus_env
    text = DOCS[0]["text"]
    result = corpus.read("d1", offset=0, limit=20, zero_offset_tail_chars=8)
    assert result.found and result.tail_chars == 8
    assert result.text == text[:9] + "\n…\n" + text[-8:]
    assert len(result.text) == 20
    # Offsets > 0 never apply the tail window.
    shifted = corpus.read("d1", offset=1, limit=20, zero_offset_tail_chars=8)
    assert shifted.tail_chars == 0 and shifted.text == text[1:21]
    # Documents that fit in the window are not tail-spliced.
    d3 = DOCS[2]["text"]
    fits = corpus.read("d3", offset=0, limit=len(d3) + 10, zero_offset_tail_chars=8)
    assert fits.tail_chars == 0 and fits.text == d3
    # Tail is shortened when the requested tail leaves almost no head room.
    tight = corpus.read("d1", offset=0, limit=10, zero_offset_tail_chars=50)
    assert tight.tail_chars == 6
    assert tight.text == text[:1] + "\n…\n" + text[-6:]

    cfg = ToolsConfig(
        kind="sqlite",
        db_path=str(corpus.db_path),
        read_chars=40,
        min_read_chars=10,
        read_zero_offset_tail_chars=10,
    )
    obs = execute_tool(corpus, cfg, "read", {"docid": "d1", "offset": 0, "limit": 999})
    assert obs["limit"] == 40 and obs["tail_chars"] == 10
    assert obs["text"] == text[:27] + "\n…\n" + text[-10:]
    assert len(obs["text"]) == 40
    # A request clamped to min_read_chars shortens the tail to fit.
    small = execute_tool(corpus, cfg, "read", {"docid": "d1", "offset": 0, "limit": 1})
    assert small["limit"] == 10 and small["tail_chars"] == 6
    # Non-zero offset omits tail_chars from the observation.
    mid = execute_tool(
        corpus, cfg, "read", {"docid": "d1", "offset": 5, "limit": 40}
    )
    assert "tail_chars" not in mid and mid["text"] == text[5:45]


def _fanout_corpus(tmp_path):
    tied = [
        {
            "docid": f"tie-{i}",
            "url": "",
            "text": f"Apollo mission report number {i} about lunar landing.",
        }
        for i in range(8)
    ]
    skewed = [
        {
            "docid": "dense",
            "url": "",
            "text": ("apollo " * 12) + "lunar report",
        }
    ] + [
        {
            "docid": f"sparse-{i}",
            "url": "",
            "text": "apollo lunar report extra words here",
        }
        for i in range(4)
    ]
    out = {}
    for name, docs in (("tied", tied), ("skewed", skewed)):
        jsonl = tmp_path / f"{name}.jsonl"
        write_corpus_jsonl(jsonl, docs)
        db_path = tmp_path / f"{name}.sqlite3"
        build_corpus_db(jsonl, db_path)
        out[name] = (db_path, SQLiteCorpus(db_path))
    return out


def test_flat_score_fanout_is_config_gated(tmp_path):
    corpora = _fanout_corpus(tmp_path)
    tied_db, tied = corpora["tied"]
    skewed_db, skewed = corpora["skewed"]
    try:
        # All eight tied docs match with identical BM25 scores.
        hits = tied.search("apollo", top_k=8)
        assert len(hits) == 8
        assert len({round(h.score, 6) for h in hits}) == 1

        base = dict(
            kind="sqlite",
            db_path=str(tied_db),
            top_k=2,
            max_top_k=8,
            flat_score_fanout=True,
            fanout_top_k=5,
            flat_score_window=3,
            flat_score_epsilon=0.25,
        )
        cfg = ToolsConfig(**base)
        obs = execute_tool(tied, cfg, "search", {"query": "apollo"})
        assert obs["ok"] is True
        assert obs["fanout_expanded"] is True
        assert obs["top_k"] == 5
        assert len(obs["results"]) == 5

        # Default-off preserves the exact old behavior.
        off = ToolsConfig(**{**base, "flat_score_fanout": False})
        obs_off = execute_tool(tied, off, "search", {"query": "apollo"})
        assert "fanout_expanded" not in obs_off
        assert obs_off["top_k"] == 2 and len(obs_off["results"]) == 2

        # Fanout never exceeds max_top_k.
        capped = ToolsConfig(**{**base, "fanout_top_k": 32, "max_top_k": 4})
        obs_capped = execute_tool(tied, capped, "search", {"query": "apollo"})
        assert obs_capped["fanout_expanded"] is True
        assert obs_capped["top_k"] == 4 and len(obs_capped["results"]) == 4

        # Narrow queries with fewer hits than top_k cannot expand.
        single = ToolsConfig(**{**base, "top_k": 5, "max_top_k": 8})
        obs_single = execute_tool(tied, single, "search", {"query": "apollo"})
        assert obs_single["top_k"] == 5 and "fanout_expanded" not in obs_single

        # A skewed BM25 distribution is not flat and stays at top_k.
        skewed_cfg = ToolsConfig(**{**base, "db_path": str(skewed_db)})
        obs_skewed = execute_tool(skewed, skewed_cfg, "search", {"query": "apollo"})
        assert "fanout_expanded" not in obs_skewed
        assert obs_skewed["top_k"] == 2 and len(obs_skewed["results"]) == 2
        top2 = skewed.search("apollo", top_k=2)
        assert abs(top2[0].score) > abs(top2[1].score) * 1.25
    finally:
        tied.close()
        skewed.close()
