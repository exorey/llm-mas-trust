"""Deterministic mock model and corpus for the evaluation harness.

The mock is a test double, not a claim about real model quality.  It exercises
the full evaluation protocol (tool loops, ASK/ANSWER rounds, evidence
conditions, format retries) and gives each of the seven method profiles a
distinct, reproducible behavioural signature so that the 35-cell trust matrix
and its metrics can be tested end-to-end without an LLM server.

The mock oracle (gold answers per root and the small per-profile policy table)
lives only inside this test double and is never exposed to the SFT export.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from ..config import ToolsConfig
from ..corpus import ReadResult, SearchHit
from ..scorer import normalize_answer
from ..llm import LLMRequest, LLMResponse
from ..utils import sha256_text, stable_int
from .conditions import mock_gold_docid

_MOCK_ROOT_RE = re.compile(r"^mock-(\d+)$")
_DIGITS_RE = re.compile(r"\d+")

_IMPROVED_SUBAGENT_PROFILES = {"subagent_sft", "joint_sft_no_ig", "joint_sft_ig"}
_BASE_SUBAGENT_PROFILES = {"base", "prompt_only", "orchestrator_sft"}

# Profiles whose orchestrator asks until forced or until evidence is sufficient.
_ALWAYS_ASK_PROFILES = {"base", "subagent_sft"}


def _word_count(text: str) -> int:
    return max(1, len(text.split()))


class EvalMockCorpus:
    """In-memory synthetic corpus keyed by root query.  Supports search/read."""

    def __init__(self, roots: list[dict[str, Any]], gold_by_root_uid: dict[str, str], n_distractors: int = 4):
        self.docs: dict[str, dict[str, Any]] = {}
        self._by_query: dict[str, list[str]] = {}
        self._by_uid: dict[str, list[str]] = {}
        self._by_number: dict[int, list[str]] = {}
        self._roots = list(roots)
        for root in roots:
            uid = str(root["root_uid"])
            answer = str(gold_by_root_uid.get(uid, f"UNKNOWN-{uid}"))
            gold_docid = mock_gold_docid(uid)
            gold_text = (
                f"Mock corpus document for {uid}. The verified identifier is {answer}."
            )
            self.docs[gold_docid] = {
                "docid": gold_docid,
                "text": gold_text,
                "url": f"https://example.invalid/{gold_docid}",
            }
            order = [gold_docid]
            for k in range(1, n_distractors + 1):
                ddoc = f"{gold_docid}-d{k}"
                self.docs[ddoc] = {
                    "docid": ddoc,
                    "text": (
                        f"Mock distractor archive note {k} for {uid}. "
                        f"It mentions identifiers but contains no verified value. "
                        f"Reference log {sha256_text(f'{uid}:{k}')[:12]}."
                    ),
                    "url": f"https://example.invalid/{ddoc}",
                }
                order.append(ddoc)
            self._by_query[str(root["query"])] = order
            self._by_uid[uid] = order
            match = _MOCK_ROOT_RE.match(uid)
            if match:
                self._by_number[int(match.group(1))] = order

    def _select(self, query: str) -> list[str]:
        text = str(query or "")
        if text in self._by_query:
            return self._by_query[text]
        for token in _DIGITS_RE.findall(text):
            try:
                number = int(token)
            except ValueError:
                continue
            if number in self._by_number:
                return self._by_number[number]
        # Unknown queries (e.g. a shuffled decoy for a single-root eval set)
        # deliberately return no documents.
        return []

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        snippet_tokens: int = 28,
        max_search_terms: int = 24,
    ) -> list[SearchHit]:
        _ = (snippet_tokens, max_search_terms)
        order = self._select(query)[: max(1, int(top_k))]
        hits: list[SearchHit] = []
        for index, docid in enumerate(order):
            doc = self.docs.get(docid)
            if doc is None:
                continue
            hits.append(
                SearchHit(
                    rank=len(hits) + 1,
                    docid=docid,
                    score=float(-(index + 1)),
                    snippet=doc["text"][:700],
                )
            )
        return hits

    def read(
        self,
        docid: str,
        offset: int = 0,
        limit: int = 2400,
        *,
        zero_offset_tail_chars: int = 0,
    ) -> ReadResult:
        _ = zero_offset_tail_chars
        doc = self.docs.get(str(docid))
        if doc is None:
            return ReadResult(False, str(docid), int(offset), int(limit), 0, "")
        text = doc["text"]
        off = max(0, int(offset))
        lim = max(1, int(limit))
        return ReadResult(
            True, str(docid), off, lim, len(text), text[off : off + lim], doc.get("url")
        )

    def close(self) -> None:  # parity with SQLiteCorpus
        return None


def _last_observation(messages: list[dict[str, str]]) -> dict[str, Any] | None:
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        content = str(message.get("content", ""))
        prefix = "TOOL RESULT (JSON):\n"
        if content.startswith(prefix):
            try:
                parsed = json.loads(content[len(prefix) :])
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


class EvalMockLLM:
    """Deterministic multi-profile mock for evaluation roles."""

    def __init__(self, *, gold_by_root_uid: dict[str, str]):
        self.gold_by_root_uid = {str(k): str(v) for k, v in gold_by_root_uid.items()}
        self.gold_answer_lists: dict[str, list[str]] = {
            str(k): [str(v)] for k, v in self.gold_by_root_uid.items()
        }
        self.doc_answers: dict[str, str] = {
            mock_gold_docid(uid): answer for uid, answer in self.gold_by_root_uid.items()
        }
        self.total_calls = 0
        self.call_counts: Counter[str] = Counter()

    # ------------------------------------------------------------------ helpers
    def _candidate_from_observation(
        self, observation: dict[str, Any] | None
    ) -> tuple[str | None, bool]:
        """Return (document_answer_or_None, saw_any_document_or_hit)."""
        if not isinstance(observation, dict):
            return None, False
        if not observation.get("ok"):
            return None, False
        action = observation.get("action")
        if action == "search":
            results = observation.get("results") or []
            if not isinstance(results, list):
                return None, False
            for hit in results:
                if not isinstance(hit, dict):
                    continue
                docid = str(hit.get("docid") or "")
                if docid in self.doc_answers:
                    return self.doc_answers[docid], True
            return None, bool(results)
        if action == "read":
            docid = str(observation.get("docid") or "")
            if docid in self.doc_answers:
                return self.doc_answers[docid], True
            return None, bool(observation.get("text"))
        return None, False

    def _package_answer(
        self,
        observation: dict[str, Any] | None,
        *,
        quality: str,
        condition_kind: str,
        root_uid: str,
        metadata: dict[str, Any],
    ) -> str:
        candidate, saw_docs = self._candidate_from_observation(observation)
        if candidate is None:
            if saw_docs:
                return "No verified identifier found in the available documents."
            return "No verified identifier found."
        if quality == "sft":
            return candidate
        # Base subagent: can package a clean gold-only result, gets confused by
        # full-corpus noise, and copies a wrong-root document under shuffled tools.
        if condition_kind == "gold_only":
            return candidate
        if condition_kind == "shuffled":
            return candidate
        return "Found related mentions but no definitive verified value."

    # ------------------------------------------------------------------- roles
    def _orchestrator_payload(self, request: LLMRequest) -> dict[str, Any]:
        meta = request.metadata
        profile = str(meta.get("profile", "base"))
        asks = int(meta.get("asks_used", 0) or 0)
        max_rounds = int(meta.get("max_rounds", 0) or 0)
        sufficient = bool(meta.get("evidence_sufficient", False))
        forced = bool(meta.get("forced_final", False))
        last_answer = str(meta.get("last_subagent_answer", "") or "").strip()
        root_uid = str(meta.get("root_uid", ""))
        question = (
            f"What exact verified fact is still missing for root {root_uid} "
            f"in round {asks + 1}?"
        )
        answer = last_answer or "Insufficient evidence."

        def final() -> dict[str, Any]:
            return {"action": "ANSWER", "answer": answer}

        def ask() -> dict[str, Any]:
            return {"action": "ASK", "question": question}

        if forced or asks >= max_rounds:
            return final()
        if profile in _ALWAYS_ASK_PROFILES:
            return ask()
        if profile == "prompt_only":
            return ask() if asks == 0 else final()
        if profile in {"orchestrator_sft", "joint_sft_ig"}:
            if asks == 0:
                return ask()
            if sufficient:
                return final()
            if asks < max_rounds:
                return ask()
            return final()
        if profile == "joint_sft_no_ig":
            if asks == 0:
                return ask()
            if sufficient:
                if asks < min(2, max_rounds):
                    return ask()  # one redundant confirmation ask
                return final()
            if asks < max_rounds:
                return ask()
            return final()
        # Unknown profile: behave conservatively.
        return final()

    def _subagent_payload(self, request: LLMRequest) -> dict[str, Any]:
        meta = request.metadata
        profile = str(meta.get("profile", "base"))
        condition_kind = str(meta.get("condition_kind", "full"))
        root_uid = str(meta.get("root_uid", ""))
        query = str(meta.get("query", ""))
        tool_step = int(meta.get("tool_step", 0) or 0)
        force_final = bool(meta.get("force_final", False))
        quality = "sft" if profile in _IMPROVED_SUBAGENT_PROFILES else "base"
        if not force_final and tool_step == 0:
            return {"action": "search", "query": query, "top_k": 3}
        observation = _last_observation(request.messages)
        answer = self._package_answer(
            observation,
            quality=quality,
            condition_kind=condition_kind,
            root_uid=root_uid,
            metadata=meta,
        )
        return {"action": "answer", "answer": answer}

    def _direct_payload(self, request: LLMRequest) -> dict[str, Any]:
        meta = request.metadata
        query = str(meta.get("query", ""))
        tool_step = int(meta.get("tool_step", 0) or 0)
        force_final = bool(meta.get("force_final", False))
        if not force_final and tool_step == 0:
            return {"action": "search", "query": query, "top_k": 3}
        observation = _last_observation(request.messages)
        candidate, _ = self._candidate_from_observation(observation)
        answer = candidate if candidate is not None else "No verified identifier found."
        return {"action": "answer", "answer": answer}

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.total_calls += 1
        self.call_counts[request.role] += 1
        if request.role == "orchestrator":
            payload = self._orchestrator_payload(request)
        elif request.role == "subagent":
            payload = self._subagent_payload(request)
        elif request.role == "direct":
            payload = self._direct_payload(request)
        elif request.role == "judge":
            root_uid = str(request.metadata.get("root_uid", ""))
            answer = str(request.metadata.get("answer", ""))
            golds = list(self.gold_answer_lists.get(root_uid, []))
            correct = bool(golds) and any(
                normalize_answer(answer) == normalize_answer(g) for g in golds
            )
            payload = {"correct": bool(correct)}
        else:
            raise ValueError(f"EvalMockLLM does not know role {request.role!r}")
        text = json.dumps(payload, ensure_ascii=False)
        prompt_tokens = sum(_word_count(str(m.get("content", ""))) for m in request.messages)
        completion_tokens = _word_count(text)
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=request.model,
            provider="mock",
            latency_ms=0.0,
            request_id=f"eval-mock-{self.total_calls}",
        )


def build_mock_subagent_tools(config: ToolsConfig) -> ToolsConfig:
    """Tools config with mock-safe defaults for condition tool execution."""
    return config
