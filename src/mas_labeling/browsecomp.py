"""BrowseComp-Plus ingestion: de-obfuscation, frozen split, and corpus DB.

Official sources (pinned revisions so a run can be reproduced exactly):

  * questions/answers: Tevatron/browsecomp-plus
      revision 144cff8e35b5eaef7e526346aa60774a9deb941f (test split, 830 rows)
      every field except ``query_id`` is XOR-obfuscated + base64 encoded with
      the published canary.  Only query_id/query/answer are read, using remote
      Parquet column projection, so the 2.8 GB of attached documents are never
      downloaded for labeling or evaluation.
  * corpus: Tevatron/browsecomp-plus-corpus
      revision b27b02bc3e45511b8b82a13e6f90ce761df726f6 (100,195 documents)
      not obfuscated; streamed from the 7 train parquet shards into the SQLite document store.

Decrypted benchmark text is benchmark data: the canary requires that it is
never published as plain text online.  Keep prepared data directories and
private caches out of any public repository or report.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator

from .corpus import CorpusBuilder
from .data import (
    BROWSECOMP_CANARY,
    decrypt_browsecomp_string,
    prepare_roots,
)
from .utils import atomic_write_json, atomic_write_text, iter_jsonl, sha256_json, utc_now

QUESTIONS_REPO = "Tevatron/browsecomp-plus"
QUESTIONS_REVISION = "144cff8e35b5eaef7e526346aa60774a9deb941f"
CORPUS_REPO = "Tevatron/browsecomp-plus-corpus"
CORPUS_REVISION = "b27b02bc3e45511b8b82a13e6f90ce761df726f6"
QUESTIONS_EXPECTED = 830
CORPUS_EXPECTED = 100_195


def _hf_fs(hf_token: str | None = None):
    try:
        from huggingface_hub import HfFileSystem
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "huggingface_hub is required to download BrowseComp-Plus; "
            "install the [data] extra or pass a local decrypted JSONL"
        ) from exc
    token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return HfFileSystem(token=token)


def decrypt_record(obj: Any, *, skip_keys: set[str] | None = None) -> Any:
    """Recursively decrypt the official BrowseComp-Plus representation."""
    skip = skip_keys or {"query_id"}
    if isinstance(obj, str):
        return decrypt_browsecomp_string(obj, BROWSECOMP_CANARY)
    if isinstance(obj, list):
        return [decrypt_record(v, skip_keys=skip) for v in obj]
    if isinstance(obj, dict):
        return {
            key: (value if key in skip else decrypt_record(value, skip_keys=skip))
            for key, value in obj.items()
        }
    return obj


def load_decrypted_questions_jsonl(path: str | Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load a private decrypted questions JSONL (query_id, query, answer)."""
    rows: list[dict[str, Any]] = []
    for row in iter_jsonl(Path(path)):
        qid = str(row.get("query_id") or row.get("id") or "").strip()
        query = str(row.get("query") or row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not qid or not query or not answer:
            raise ValueError(f"malformed decrypted question row: {row!r}")
        rows.append({"query_id": qid, "query": query, "answer": answer})
        if limit is not None and len(rows) >= limit:
            break
    return rows


def fetch_questions(
    private_cache: str | Path | None = None,
    *,
    revision: str = QUESTIONS_REVISION,
    limit: int | None = None,
    hf_token: str | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Download + decrypt the official questions using Parquet column projection."""
    cache_path = Path(private_cache) if private_cache else None
    if cache_path is not None and cache_path.exists() and not force:
        rows = load_decrypted_questions_jsonl(cache_path, limit=limit)
        if rows:
            return rows
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("pyarrow is required to download BrowseComp-Plus") from exc
    fs = _hf_fs(hf_token)
    pattern = f"datasets/{QUESTIONS_REPO}@{revision}/data/test-*.parquet"
    files = sorted(fs.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no question parquet files matched {pattern}")
    rows: list[dict[str, Any]] = []
    for fp in files:
        with fs.open(fp, "rb") as handle:
            table = pq.read_table(handle, columns=["query_id", "query", "answer"])
        qids = table.column("query_id").to_pylist()
        queries = table.column("query").to_pylist()
        answers = table.column("answer").to_pylist()
        for qid, enc_query, enc_answer in zip(qids, queries, answers):
            rows.append(
                {
                    "query_id": str(qid),
                    "query": decrypt_browsecomp_string(str(enc_query), BROWSECOMP_CANARY),
                    "answer": decrypt_browsecomp_string(str(enc_answer), BROWSECOMP_CANARY),
                }
            )

    def sort_key(row: dict[str, Any]):
        try:
            return (0, int(row["query_id"]), "")
        except ValueError:
            return (1, 0, row["query_id"])

    rows.sort(key=sort_key)
    if len(rows) != QUESTIONS_EXPECTED or len({r["query_id"] for r in rows}) != QUESTIONS_EXPECTED:
        raise RuntimeError(
            f"expected {QUESTIONS_EXPECTED} distinct BrowseComp-Plus questions, got {len(rows)}"
        )
    for row in rows:
        if not row["query"].strip() or not row["answer"].strip():
            raise RuntimeError(f"empty decrypted field for query_id={row['query_id']!r}")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            cache_path,
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        )
    if limit is not None:
        return rows[:limit]
    return rows


def prepare_browsecomp_dataset(
    out_dir: str | Path,
    *,
    eval_fraction: float = 0.2,
    salt: str = "browsecomp-plus-labeling-v1",
    limit: int | None = None,
    private_cache: str | Path | None = None,
    questions_jsonl: str | Path | None = None,
    revision: str = QUESTIONS_REVISION,
    hf_token: str | None = None,
    force_download: bool = False,
) -> dict[str, Any]:
    """Write public roots, gold, and the frozen split manifest to `out_dir`."""
    if questions_jsonl is not None:
        questions = load_decrypted_questions_jsonl(questions_jsonl, limit=limit)
    else:
        questions = fetch_questions(
            private_cache,
            revision=revision,
            limit=limit,
            hf_token=hf_token,
            force=force_download,
        )
    if limit is None and questions_jsonl is None and len(questions) != QUESTIONS_EXPECTED:
        raise RuntimeError(f"expected {QUESTIONS_EXPECTED} questions, got {len(questions)}")
    records = (
        (
            "browsecomp_plus",
            {
                "query_id": row["query_id"],
                "query": row["query"],
                "answer": row["answer"],
                "corpus_id": "browsecomp-plus-corpus",
                "verified": True,
            },
        )
        for row in questions
    )
    manifest = prepare_roots(
        records,
        out_dir,
        eval_fraction=eval_fraction,
        salt=salt,
    )
    manifest = {
        **manifest,
        "source": {
            "provider": "browsecomp_plus",
            "repo": QUESTIONS_REPO,
            "revision": revision,
            "limit": limit,
        },
    }
    atomic_write_json(Path(out_dir) / "split_manifest.json", manifest)
    return manifest


def iter_corpus_parquet(
    *,
    revision: str = CORPUS_REVISION,
    limit: int | None = None,
    hf_token: str | None = None,
) -> Iterator[tuple[str, str, str]]:
    """Yield (docid, text, url) rows from the official corpus in shard order."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("pyarrow is required to download the corpus") from exc
    fs = _hf_fs(hf_token)
    pattern = f"datasets/{CORPUS_REPO}@{revision}/data/train-*.parquet"
    files = sorted(fs.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no corpus parquet files matched {pattern}")
    emitted = 0
    for fp in files:
        with fs.open(fp, "rb") as handle:
            parquet = pq.ParquetFile(handle)
            names = set(parquet.schema_arrow.names)
            missing = {"docid", "text", "url"} - names
            if missing:
                raise RuntimeError(f"corpus parquet {fp} missing columns {sorted(missing)}")
            for batch in parquet.iter_batches(batch_size=1000, columns=["docid", "text", "url"]):
                docids = batch.column("docid").to_pylist()
                texts = batch.column("text").to_pylist()
                urls = batch.column("url").to_pylist()
                for docid, text, url in zip(docids, texts, urls):
                    yield str(docid), str(text or ""), str(url or "")
                    emitted += 1
                    if limit is not None and emitted >= limit:
                        return


def build_browsecomp_corpus_db(
    db_path: str | Path,
    *,
    revision: str = CORPUS_REVISION,
    limit: int | None = None,
    hf_token: str | None = None,
    batch_size: int = 500,
    local_parquet_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Stream the official corpus into the SQLite document store and write a sidecar manifest."""
    builder = CorpusBuilder(db_path, batch_size=batch_size)
    if local_parquet_dir is not None:
        import pyarrow.parquet as pq

        files = sorted(Path(local_parquet_dir).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet files in {local_parquet_dir}")
        emitted = 0
        stop = False
        for file in files:
            parquet = pq.ParquetFile(file)
            for batch in parquet.iter_batches(batch_size=1000, columns=["docid", "text", "url"]):
                for docid, text, url in zip(
                    batch.column("docid").to_pylist(),
                    batch.column("text").to_pylist(),
                    batch.column("url").to_pylist(),
                ):
                    builder.add(str(docid), str(text or ""), str(url or ""))
                    emitted += 1
                    if limit is not None and emitted >= limit:
                        stop = True
                        break
                if stop:
                    break
            if stop:
                break
    else:
        for docid, text, url in iter_corpus_parquet(
            revision=revision, limit=limit, hf_token=hf_token
        ):
            builder.add(docid, text, url)
    result = builder.finish()
    if limit is None and result["documents"] != CORPUS_EXPECTED:
        raise RuntimeError(
            f"expected {CORPUS_EXPECTED} corpus documents, got {result['documents']}"
        )
    corpus_version = sha256_json(
        {"corpus": CORPUS_REPO, "revision": revision, "documents": result["documents"]}
    )[:16]
    manifest = {
        "schema_version": 1,
        "source": {
            "repo": CORPUS_REPO,
            "revision": revision,
            "limit": limit,
            "local_parquet_dir": str(local_parquet_dir) if local_parquet_dir else None,
        },
        "documents": result["documents"],
        "db_path": str(Path(db_path).resolve()),
        "size_bytes": result["size_bytes"],
        "corpus_version": corpus_version,
        "built_at": utc_now(),
        "notes": "Corpus is not obfuscated upstream. Keep DB offline; benchmark canary applies.",
    }
    sidecar = Path(str(db_path) + ".manifest.json")
    atomic_write_json(sidecar, manifest)
    result["corpus_version"] = corpus_version
    result["manifest_path"] = str(sidecar)
    return result


def load_corpus_manifest(db_path: str | Path) -> dict[str, Any] | None:
    sidecar = Path(str(db_path) + ".manifest.json")
    if not sidecar.exists():
        return None
    return json.loads(sidecar.read_text(encoding="utf-8"))
