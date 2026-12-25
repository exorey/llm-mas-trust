"""Deterministic exact/near-duplicate detection for selected dialogue pairs."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

from .utils import sha256_json

_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def normalize_for_dedup(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _WS_RE.sub(" ", text).strip()
    return text


def canonical_pair_hash(question: str, answer: str) -> str:
    return sha256_json([normalize_for_dedup(question), normalize_for_dedup(answer)])


def _stable_shingle(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def _shingles(text: str, n: int) -> set[int]:
    tokens = _TOKEN_RE.findall(normalize_for_dedup(text))
    if not tokens:
        return set()
    if len(tokens) < n:
        return {_stable_shingle(" ".join(tokens))}
    return {_stable_shingle(" ".join(tokens[i : i + n])) for i in range(len(tokens) - n + 1)}


def jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True, slots=True)
class PairFingerprint:
    exact_hash: str
    shingles: frozenset[int]


def fingerprint(question: str, answer: str, shingle_size: int = 3) -> PairFingerprint:
    return PairFingerprint(
        exact_hash=canonical_pair_hash(question, answer),
        shingles=frozenset(_shingles(question + " " + answer, shingle_size)),
    )


def is_near_duplicate(
    candidate: PairFingerprint,
    existing: list[PairFingerprint],
    *,
    threshold: float,
) -> bool:
    for other in existing:
        if candidate.exact_hash == other.exact_hash:
            return True
        if jaccard(set(candidate.shingles), set(other.shingles)) >= threshold:
            return True
    return False
