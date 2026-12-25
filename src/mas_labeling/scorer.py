"""Ground-truth scoring boundary.

This is the only module that opens the gold file.  Agent payloads, LLM
requests, tools, caches used to build prompts, and exports never receive a
GoldRecord.  ScoreResult contains a binary score and a public error flag, not
the reference answer.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .utils import iter_jsonl, sha256_json

_WS_RE = re.compile(r"\s+")
_EDGE_PUNCT_RE = re.compile(r"^[\s\"'`“”‘’()\[\]{}<>]+|[\s\"'`“”‘’()\[\]{}<>.,;:!?]+$")


def normalize_answer(text: str | None) -> str:
    """Conservative normalization for a deterministic exact-match scorer.

    BrowseComp-Plus's official leaderboard uses an LLM judge; this scorer is
    deterministic and cheap for the K-sample labeling loop.  Its version is
    logged on every score so a judge can be substituted explicitly later.
    """
    if text is None:
        return ""
    value = unicodedata.normalize("NFKC", str(text)).casefold()
    value = _EDGE_PUNCT_RE.sub("", value)
    value = _WS_RE.sub(" ", value)
    return value.strip()


@dataclass(frozen=True, slots=True)
class GoldRecord:
    root_uid: str
    answers: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ScoreResult:
    score: int
    matched: bool
    answer_missing: bool
    scorer_version: str


class Scorer:
    version = "normalized-exact-v1"

    def __init__(self, gold: dict[str, GoldRecord]):
        self._gold = dict(gold)
        self._gold_hashes = {uid: sha256_json(list(rec.answers)) for uid, rec in self._gold.items()}
        self._cache: dict[tuple[str, str], bool] = {}

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "Scorer":
        gold: dict[str, GoldRecord] = {}
        for row in iter_jsonl(Path(path)):
            root_uid = str(row["root_uid"])
            raw_answers = row.get("answers")
            if raw_answers is None and "answer" in row:
                raw_answers = [row["answer"]]
            if isinstance(raw_answers, str):
                raw_answers = [raw_answers]
            answers = tuple(str(a) for a in (raw_answers or []) if str(a).strip())
            if not answers:
                raise ValueError(f"gold record {root_uid!r} has no answers")
            if root_uid in gold:
                raise ValueError(f"duplicate gold record {root_uid!r}")
            gold[root_uid] = GoldRecord(root_uid=root_uid, answers=answers)
        if not gold:
            raise ValueError(f"no gold records in {path}")
        return cls(gold)

    def has_gold(self, root_uid: str) -> bool:
        return root_uid in self._gold

    def gold_digest(self) -> str:
        return sha256_json(sorted(self._gold_hashes.items()))

    def score(self, root_uid: str, answer: str | None) -> ScoreResult:
        if root_uid not in self._gold:
            raise KeyError(f"no gold record for {root_uid!r}")
        if answer is None:
            return ScoreResult(0, False, True, self.version)
        normalized = normalize_answer(answer)
        if not normalized:
            return ScoreResult(0, False, True, self.version)
        key = (root_uid, normalized)
        if key not in self._cache:
            self._cache[key] = any(normalized == normalize_answer(g) for g in self._gold[root_uid].answers)
        matched = self._cache[key]
        return ScoreResult(1 if matched else 0, matched, False, self.version)

    def __repr__(self) -> str:  # avoid accidentally printing gold records
        return f"Scorer(version={self.version!r}, records={len(self._gold)})"


def load_public_roots(path: str | Path) -> list[dict]:
    """Load the agent-facing root file and reject forbidden gold fields."""
    forbidden = {"answer", "answers", "gold", "gold_docs", "evidence_docs", "negative_docs"}
    roots: list[dict] = []
    for row in iter_jsonl(Path(path)):
        leaked = forbidden & set(row)
        if leaked:
            raise ValueError(f"public roots file contains gold field(s): {sorted(leaked)}")
        roots.append(row)
    return roots
