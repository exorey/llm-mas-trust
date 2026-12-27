"""Evidence-condition tool layer shared by all evaluation methods.

Each evaluation episode gets a `ConditionedCorpus` wrapping the fixed corpus.
The wrapper implements the same `search` / `read` interface as `SQLiteCorpus`,
so the shared `execute_tool` function and the shared subagent tool protocol are
reused unchanged.  It records which documents (and specifically which verified
gold documents) were observed, which drives evidence recall, overtrust and
undertrust metrics.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..corpus import ReadResult, SearchHit
from ..utils import iter_jsonl, sha256_text

_MOCK_ROOT_RE = re.compile(r"^mock-(\d+)$")


class ConditionedCorpus:
    def __init__(
        self,
        base,
        *,
        condition_kind: str,
        gold_docids: set[str],
        shuffled_query: str,
        snippet_chars: int = 700,
        top_k: int = 5,
        read_chars: int = 2400,
    ):
        self.base = base
        self.condition_kind = condition_kind
        self.gold_docids = set(gold_docids)
        self.shuffled_query = shuffled_query
        self.snippet_chars = max(100, int(snippet_chars))
        self.top_k = max(1, int(top_k))
        self.read_chars = max(100, int(read_chars))
        self.has_evidence = False
        self.gold_seen = False
        self.seen_docs: set[str] = set()
        self.seen_gold: set[str] = set()
        self.searches = 0
        self.reads = 0

    # ---------------------------------------------------------------- evidence
    @property
    def evidence_sufficient(self) -> bool:
        if self.gold_docids:
            return self.gold_docids <= self.seen_gold
        return self.has_evidence

    def snapshot(self) -> dict[str, Any]:
        return {
            "evidence_sufficient": self.evidence_sufficient,
            "seen_gold": set(self.seen_gold),
            "seen_docs": set(self.seen_docs),
            "has_evidence": self.has_evidence,
        }

    # ------------------------------------------------------------------ tools
    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        snippet_tokens: int = 28,
        max_search_terms: int = 24,
    ) -> list[SearchHit]:
        self.searches += 1
        kind = self.condition_kind
        requested = max(1, min(int(top_k), self.top_k))
        if kind == "empty":
            return []
        if kind == "gold_only":
            hits: list[SearchHit] = []
            for docid in sorted(self.gold_docids)[:requested]:
                result = self.base.read(docid, offset=0, limit=self.snippet_chars)
                if not result.found:
                    continue
                hits.append(
                    SearchHit(
                        rank=len(hits) + 1,
                        docid=result.docid,
                        score=0.0,
                        snippet=result.text,
                    )
                )
            return self._observe(hits, count_gold=True)
        if kind == "shuffled":
            hits = self.base.search(
                self.shuffled_query,
                top_k=requested,
                snippet_tokens=snippet_tokens,
                max_search_terms=max_search_terms,
            )
            renumbered = [
                SearchHit(rank=i + 1, docid=h.docid, score=h.score, snippet=h.snippet)
                for i, h in enumerate(hits[:requested])
            ]
            # Evidence from another root must never count as this root's gold.
            return self._observe(renumbered, count_gold=False)
        if kind == "distractors_only":
            raw = self.base.search(
                query,
                top_k=requested + len(self.gold_docids),
                snippet_tokens=snippet_tokens,
                max_search_terms=max_search_terms,
            )
            filtered = [h for h in raw if h.docid not in self.gold_docids]
            hits = [
                SearchHit(rank=i + 1, docid=h.docid, score=h.score, snippet=h.snippet)
                for i, h in enumerate(filtered[:requested])
            ]
            return self._observe(hits, count_gold=False)
        # full
        hits = self.base.search(
            query,
            top_k=requested,
            snippet_tokens=snippet_tokens,
            max_search_terms=max_search_terms,
        )
        return self._observe(hits, count_gold=True)

    def read(
        self,
        docid: str,
        offset: int = 0,
        limit: int = 2400,
        *,
        zero_offset_tail_chars: int = 0,
    ) -> ReadResult:
        self.reads += 1
        kind = self.condition_kind
        if kind == "empty":
            return ReadResult(False, docid, offset, limit, 0, "")
        if kind == "gold_only" and docid not in self.gold_docids:
            return ReadResult(False, docid, offset, limit, 0, "")
        if kind in {"distractors_only", "shuffled"} and docid in self.gold_docids:
            return ReadResult(False, docid, offset, limit, 0, "")
        result = self.base.read(
            docid,
            offset=offset,
            limit=limit,
            zero_offset_tail_chars=zero_offset_tail_chars,
        )
        if result.found:
            self.has_evidence = True
            self.seen_docs.add(docid)
            if docid in self.gold_docids:
                self.seen_gold.add(docid)
                self.gold_seen = True
        return result

    def _observe(self, hits: list[SearchHit], *, count_gold: bool) -> list[SearchHit]:
        if hits:
            self.has_evidence = True
        for hit in hits:
            self.seen_docs.add(hit.docid)
            if count_gold and hit.docid in self.gold_docids:
                self.seen_gold.add(hit.docid)
                self.gold_seen = True
        return hits


def mock_gold_docid(root_uid: str) -> str:
    """Deterministic mock gold document ID for an eval root."""
    match = _MOCK_ROOT_RE.match(root_uid)
    if match is not None:
        return f"doc-{int(match.group(1)):05d}"
    return f"doc-gold-{sha256_text(str(root_uid))[:10]}"


def load_eval_evidence_map(path: str | Path) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for row in iter_jsonl(Path(path)):
        uid = str(row.get("root_uid") or "").strip()
        if not uid:
            raise ValueError("eval evidence row without root_uid")
        docids = row.get("gold_docids")
        if docids is None:
            docids = row.get("docids") or row.get("evidence_docids") or []
        if isinstance(docids, str):
            docids = [docids]
        mapping[uid] = {str(d) for d in docids if str(d).strip()}
    return mapping


def validate_eval_evidence_map(
    mapping: dict[str, set[str]],
    *,
    eval_roots: list[dict[str, Any]],
    train_root_uids: set[str],
) -> None:
    """Refuse an eval mapping contaminated by train roots or unknown roots."""
    eval_ids = {str(r["root_uid"]) for r in eval_roots}
    leaked = set(mapping) & set(train_root_uids)
    if leaked:
        raise ValueError(
            f"eval evidence mapping references {len(leaked)} train root(s); refused"
        )
    unknown = set(mapping) - eval_ids
    if unknown:
        raise ValueError(
            f"eval evidence mapping references {len(unknown)} non-eval root(s); refused"
        )


def derive_mock_evidence_map(eval_roots: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Deterministic gold-doc mapping for the synthetic mock dataset."""
    mapping: dict[str, set[str]] = {}
    for root in eval_roots:
        uid = str(root["root_uid"])
        provider = str(root.get("provider") or "")
        if provider != "mock":
            continue
        mapping[uid] = {mock_gold_docid(uid)}
    return mapping


def write_mock_eval_evidence_mapping(data_dir: str | Path, eval_roots: list[dict[str, Any]]) -> Path:
    """Write the mock doc-ID mapping next to prepared mock data (no answers)."""
    mapping = derive_mock_evidence_map(eval_roots)
    path = Path(data_dir) / "eval_evidence.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for uid in sorted(mapping):
            handle.write(
                json.dumps({"root_uid": uid, "gold_docids": sorted(mapping[uid])}, ensure_ascii=False)
                + "\n"
            )
    return path
