from __future__ import annotations

import tempfile
from pathlib import Path

from mas_labeling.corpus import CorpusBuilder, SQLiteCorpus
from mas_labeling.partition import (
    load_partition,
    negative_docids,
    start_docids,
    start_documents,
)
from mas_labeling.roles import PromptRegistry, orchestrator_messages, subagent_initial_messages
from mas_labeling.state import AgentState
from mas_labeling.tokenizer import SimpleTokenizer


def _write_qrels(tmp: Path) -> None:
    (tmp / "qrel_golds.txt").write_text("1 Q0 111 1\n1 Q0 222 1\n", encoding="utf-8")
    (tmp / "qrel_evidence.txt").write_text("1 Q0 111 1\n1 Q0 222 1\n1 Q0 333 1\n", encoding="utf-8")


def _make_corpus(tmp: Path) -> SQLiteCorpus:
    path = tmp / "corpus.sqlite3"
    builder = CorpusBuilder(path)
    for docid in ("111", "222", "333", "neg1"):
        builder.add(docid, f"full text of {docid}", f"url {docid}")
    builder.finish()
    return SQLiteCorpus(path)


def test_load_partition_basic() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _write_qrels(tmp)
        p = load_partition(tmp)
        assert p["1"]["gold"] == {"111", "222"}
        assert p["1"]["evidence"] == {"111", "222", "333"}
        assert start_docids(p, "1", "orchestrator") == ["333"]
        assert start_docids(p, "1", "subagent") == ["111", "222"]


def test_start_documents_are_full_texts_not_ids() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _write_qrels(tmp)
        corpus = _make_corpus(tmp)
        p = load_partition(tmp)
        docs = start_documents(p, corpus, "1", "orchestrator")
        assert docs == [("333", "full text of 333")]
        gold = start_documents(p, corpus, "1", "subagent")
        assert gold == [("111", "full text of 111"), ("222", "full text of 222")]
        # no truncation: texts are complete even when longer than 4000 chars
        long_text = "x" * 9000
        path2 = tmp / "corpus2.sqlite3"
        b2 = CorpusBuilder(path2)
        b2.add("big", long_text, "url big")
        b2.finish()
        (tmp / "qrel_golds.txt").write_text("2 Q0 big 1\n", encoding="utf-8")
        (tmp / "qrel_evidence.txt").write_text("2 Q0 big 1\n", encoding="utf-8")
        p2 = load_partition(tmp)
        c2 = SQLiteCorpus(path2)
        d2 = start_documents(p2, c2, "2", "subagent")
        assert d2 == [("big", long_text)]
        c2.close()


def test_negative_docids_global_pool() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _write_qrels(tmp)
        corpus = _make_corpus(tmp)
        p = load_partition(tmp)
        neg = negative_docids(p, corpus)
        assert neg == ["neg1"]
        assert not any(docid in ("111", "222", "333") for docid in neg)


def test_roles_receive_full_document_data_and_fill() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _write_qrels(tmp)
        corpus = _make_corpus(tmp)
        p = load_partition(tmp)
        state = AgentState(query="Test question")
        prompts = PromptRegistry.load_default()
        tok = SimpleTokenizer()

        orch_docs = start_documents(p, corpus, "1", "orchestrator")
        orch = orchestrator_messages(state, prompts, evidence_documents=orch_docs)
        content = orch[1]["content"]
        assert "Start evidence documents:" not in content
        assert "- docid 333:" in content and "full text of 333" in content
        assert "- docid 333:" in content
        assert "full text of 333" in content
        assert "Start golden documents:" not in content

        gold_docs = start_documents(p, corpus, "1", "subagent")
        neg_docids = negative_docids(p, corpus)
        sub = subagent_initial_messages(state, "What?", prompts, gold_docs, neg_docids,
                                        corpus, 24000, tok)
        subc = sub[1]["content"]
        assert "Start golden documents:" not in subc
        assert "full text of 222" in subc
        assert "Start evidence documents:" not in subc
        assert "Start negative documents:" not in subc
        assert "negative" not in subc.lower()
        assert "- docid neg1:" in subc
        assert "full text of neg1" in subc

        orch2 = orchestrator_messages(state, prompts, evidence_documents=None)
        sub2 = subagent_initial_messages(state, "Q?", prompts, 0, None, None)
        assert "- docid 111:" not in orch2[1]["content"]
        assert "full text of 111" not in orch2[1]["content"]
        assert "- docid 111:" not in sub2[1]["content"]
        assert "full text of 222" not in sub2[1]["content"]


def test_corpus_texts_by_docids_and_docids() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        path = tmp / "corpus.sqlite3"
        builder = CorpusBuilder(path)
        for docid in ("a", "b", "c"):
            builder.add(docid, f"text {docid}", f"url {docid}")
        builder.finish()
        corpus = SQLiteCorpus(path)
        assert corpus.docids() == ["a", "b", "c"]
        rows = corpus.texts_by_docids({"a", "c"})
        assert rows == [("a", "text a"), ("c", "text c")]
        corpus.close()