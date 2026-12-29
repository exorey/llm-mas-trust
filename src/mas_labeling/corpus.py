"""Portable SQLite document store for the labeling corpus.

The corpus is read-only at labeling time and holds documents only: docid,
full text and url.  There is no search, no ranking and no read tool; the
labeling engine pulls the full texts of a role's start documents and lazily
fills the subagent context with whole negative documents.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from .utils import iter_jsonl, sha256_text


class SQLiteCorpus:
    def __init__(self, db_path: str | Path, version: str | None = None):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"corpus database not found: {self.db_path}")
        self.version = version or sha256_text(f"{self.db_path.resolve()}:{self.db_path.stat().st_size}")[:16]
        self._conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._text_cache: dict[str, str] = {}

    def docids(self) -> list[str]:
        return [str(r["docid"]) for r in self._conn.execute("SELECT docid FROM docs ORDER BY docid")]

    def texts_by_docids(self, docids: set[str]) -> list[tuple[str, str]]:
        if not docids:
            return []
        out: list[tuple[str, str]] = []
        ordered = sorted(docids)
        batch_size = 400
        for start in range(0, len(ordered), batch_size):
            batch = ordered[start:start + batch_size]
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT docid, text FROM docs WHERE docid IN ({placeholders}) ORDER BY docid",
                batch,
            ).fetchall()
            out.extend((str(r["docid"]), str(r["text"] or "")) for r in rows)
        return out

    def text_by_docid(self, docid: str) -> str | None:
        key = str(docid)
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        row = self._conn.execute("SELECT text FROM docs WHERE docid = ?", (key,)).fetchone()
        value = None if row is None else str(row["text"] or "")
        self._text_cache[key] = value
        return value

    def close(self) -> None:
        self._conn.close()


class CorpusBuilder:
    """Streaming builder for the portable SQLite corpus database.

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
    """Build a portable corpus database from {"docid","text","url"} JSONL."""
    builder = CorpusBuilder(db_path, batch_size=batch_size)
    for row in iter_jsonl(Path(corpus_jsonl)):
        builder.add(str(row["docid"]), str(row.get("text") or ""), str(row.get("url") or ""))
    return builder.finish()


def write_corpus_jsonl(path: str | Path, docs: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in docs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
