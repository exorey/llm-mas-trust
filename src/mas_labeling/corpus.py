"""Fixed-corpus search/read tools backed by SQLite FTS5.

The corpus is read-only for labeling.  On an A100 host this runs on CPU while
vLLM uses the GPU; it is deliberately not an in-process embedding model.
Snippets and read windows are bounded so an 8k-token BrowseComp-Plus document
cannot be pasted wholesale into every subagent call.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .config import ToolsConfig
from .utils import iter_jsonl, sha256_text

_TERM_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class SearchHit:
    rank: int
    docid: str
    score: float
    snippet: str


@dataclass(frozen=True)
class ReadResult:
    found: bool
    docid: str
    offset: int
    limit: int
    total_chars: int
    text: str
    url: str | None = None
    tail_chars: int = 0


_TAIL_SEPARATOR = "\n…\n"


def _quote_terms(query: str, max_terms: int = 24) -> str:
    terms = _TERM_RE.findall(query)
    # FTS5 OR semantics: recall matters more than precision for an initial lookup.
    return " OR ".join(
        '"' + t.replace('"', '""') + '"' for t in terms[: max(1, int(max_terms))]
    )


class SQLiteCorpus:
    def __init__(self, db_path: str | Path, version: str | None = None):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"corpus database not found: {self.db_path}")
        self.version = version or sha256_text(f"{self.db_path.resolve()}:{self.db_path.stat().st_size}")[:16]
        self._conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        snippet_tokens: int = 28,
        max_search_terms: int = 24,
    ) -> list[SearchHit]:
        fts_query = _quote_terms(query, max_terms=max_search_terms)
        if not fts_query:
            return []
        rows = self._conn.execute(
            """
            SELECT f.docid AS docid,
                   bm25(docs_fts) AS score,
                   snippet(docs_fts, 1, '', '', ' … ', ?) AS snippet
            FROM docs_fts AS f
            WHERE docs_fts MATCH ?
            ORDER BY bm25(docs_fts) ASC, f.docid ASC
            LIMIT ?
            """,
            (max(1, int(snippet_tokens)), fts_query, max(1, int(top_k))),
        ).fetchall()
        return [
            SearchHit(rank=i + 1, docid=str(row["docid"]), score=float(row["score"]), snippet=str(row["snippet"]))
            for i, row in enumerate(rows)
        ]

    def read(
        self,
        docid: str,
        offset: int = 0,
        limit: int = 2400,
        *,
        zero_offset_tail_chars: int = 0,
    ) -> ReadResult:
        row = self._conn.execute("SELECT docid, text, url FROM docs WHERE docid = ?", (docid,)).fetchone()
        if row is None:
            return ReadResult(False, docid, offset, limit, 0, "")
        text = str(row["text"] or "")
        offset = max(0, int(offset))
        limit = max(1, int(limit))
        total_chars = len(text)
        body = text[offset : offset + limit]
        used_tail = 0
        requested_tail = int(zero_offset_tail_chars)
        if (
            requested_tail > 0
            and offset == 0
            and total_chars > limit
            and limit > len(_TAIL_SEPARATOR) + 1
        ):
            tail = min(requested_tail, limit - len(_TAIL_SEPARATOR) - 1)
            if tail > 0:
                head_len = max(0, limit - len(_TAIL_SEPARATOR) - tail)
                body = text[:head_len] + _TAIL_SEPARATOR + text[-tail:]
                used_tail = tail
        return ReadResult(
            found=True,
            docid=docid,
            offset=offset,
            limit=limit,
            total_chars=total_chars,
            text=body,
            url=str(row["url"] or ""),
            tail_chars=used_tail,
        )

    def close(self) -> None:
        self._conn.close()


class CorpusBuilder:
    """Streaming builder for the portable SQLite FTS5 fixed-corpus database.

    Used both by the JSONL builder and by the BrowseComp-Plus parquet download
    script, so the 100k-document corpus never has to be materialised in RAM.
    """

    def __init__(self, db_path: str | Path, *, batch_size: int = 500):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists():
            self.db_path.unlink()
        self.batch_size = max(1, batch_size)
        self._batch: list[tuple[str, str, str]] = []
        self._seen: set[str] = set()
        self.count = 0
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(
            """
            CREATE TABLE docs (
                docid TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                url TEXT
            );
            CREATE VIRTUAL TABLE docs_fts USING fts5(
                docid UNINDEXED,
                text,
                tokenize='porter unicode61'
            );
            """
        )

    def add(self, docid: str, text: str, url: str = "") -> None:
        docid = str(docid)
        if docid in self._seen:
            return
        self._seen.add(docid)
        self._batch.append((docid, str(text or ""), str(url or "")))
        self.count += 1
        if len(self._batch) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self._batch:
            return
        self._conn.executemany(
            "INSERT INTO docs(docid, text, url) VALUES (?, ?, ?)",
            [(d, t, u) for d, t, u in self._batch],
        )
        self._conn.executemany(
            "INSERT INTO docs_fts(docid, text) VALUES (?, ?)",
            [(d, t) for d, t, _ in self._batch],
        )
        self._conn.commit()
        self._batch.clear()

    def finish(self) -> dict[str, Any]:
        self.flush()
        self._conn.execute("PRAGMA optimize")
        self._conn.commit()
        self._conn.close()
        return {
            "documents": self.count,
            "db_path": str(self.db_path),
            "size_bytes": self.db_path.stat().st_size,
        }


def build_corpus_db(corpus_jsonl: str | Path, db_path: str | Path, *, batch_size: int = 500) -> dict[str, Any]:
    """Build a portable FTS5 corpus database from {"docid","text","url"} JSONL."""
    builder = CorpusBuilder(db_path, batch_size=batch_size)
    for row in iter_jsonl(Path(corpus_jsonl)):
        builder.add(str(row["docid"]), str(row.get("text") or ""), str(row.get("url") or ""))
    return builder.finish()


def _tool_params(config: ToolsConfig) -> tuple[int, int, int]:
    return (
        max(1, config.top_k),
        max(1, config.snippet_chars),
        max(config.min_read_chars, config.read_chars),
    )


def _flat_score_window(hits: list[SearchHit], config: ToolsConfig) -> bool:
    """True when BM25 scores in the top window are nearly tied.

    SQLite FTS5 returns negative BM25 scores (more negative = better).  We
    compare the spread of the top `flat_score_window` hits relative to the best
    magnitude; a relative spread <= `flat_score_epsilon` is "flat".
    """
    window = hits[: max(2, int(config.flat_score_window))]
    if len(window) < 2:
        return False
    magnitudes = [abs(float(hit.score)) for hit in window]
    best = max(magnitudes)
    if best <= 0.0:
        return False
    spread = max(magnitudes) - min(magnitudes)
    return (spread / best) <= float(config.flat_score_epsilon)


def execute_tool(corpus: SQLiteCorpus | None, config: ToolsConfig, action: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one subagent tool action and return an agent-safe observation."""
    if action == "search":
        if corpus is None:
            return {"ok": False, "error": "search tool is disabled"}
        query = str(payload.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "search query is empty"}
        requested_k = int(payload.get("top_k") or config.top_k)
        top_k = max(1, min(requested_k, config.agent_max_top_k))
        expanded = False
        search_k = top_k
        if config.flat_score_fanout:
            search_k = max(top_k, config.effective_fanout_top_k)
        hits = corpus.search(
            query,
            top_k=search_k,
            snippet_tokens=config.snippet_tokens,
            max_search_terms=config.max_search_terms,
        )
        if config.flat_score_fanout and search_k > top_k and _flat_score_window(hits, config):
            hits = hits[:search_k]
            expanded = len(hits) > top_k
        else:
            hits = hits[:top_k]
        results = []
        for hit in hits:
            results.append(
                {
                    "rank": hit.rank,
                    "docid": hit.docid,
                    "score": round(hit.score, 4),
                    "snippet": hit.snippet[: config.snippet_chars],
                }
            )
        observation: dict[str, Any] = {
            "ok": True,
            "action": "search",
            "query": query,
            "top_k": len(results) if expanded else top_k,
            "results": results,
        }
        if expanded:
            observation["fanout_expanded"] = True
        return observation
    if action == "read":
        if corpus is None:
            return {"ok": False, "error": "read tool is disabled"}
        docid = str(payload.get("docid") or "").strip()
        if not docid:
            return {"ok": False, "error": "read docid is empty"}
        offset = max(0, int(payload.get("offset") or 0))
        limit = int(payload.get("limit") or config.read_chars)
        limit = max(config.min_read_chars, min(limit, config.read_chars))
        result = corpus.read(
            docid,
            offset=offset,
            limit=limit,
            zero_offset_tail_chars=config.read_zero_offset_tail_chars,
        )
        if not result.found:
            return {"ok": False, "error": f"document {docid!r} not found"}
        observation = {
            "ok": True,
            "action": "read",
            "docid": result.docid,
            "offset": result.offset,
            "limit": result.limit,
            "total_chars": result.total_chars,
            "text": result.text,
            "url": result.url,
        }
        if result.tail_chars:
            observation["tail_chars"] = result.tail_chars
        return observation
    return {"ok": False, "error": f"unknown tool action {action!r}"}


def write_corpus_jsonl(path: str | Path, docs: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in docs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
