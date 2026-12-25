"""LLM request/response types, deterministic mock, and async OpenAI client.

The labeling controller never loads a 70B model in-process.  On an A100 host it
talks over HTTP to a vLLM OpenAI-compatible server (prefix caching, continuous
batching, tensor parallelism); in the cloud the same client talks to any
compatible API.  Per-role semaphores, token buckets, retries and budget
reservations live in `sampler.py` and this client.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import LLMConfig, ModelConfig
from .scorer import normalize_answer
from .utils import canonical_json, sha256_text, stable_seed


@dataclass(frozen=True)
class LLMRequest:
    role: str
    messages: list[dict[str, str]]
    model: str
    temperature: float
    max_tokens: int
    seed: int | None = None
    sample_slot: str = ""
    sample_idx: int = 0
    prompt_version: str = ""
    prompt_sha256: str = ""
    state_hash: str = ""
    # Metadata is for deterministic mocks / diagnostics only; never serialized
    # into messages sent to a real model and never part of the cache key.
    metadata: dict[str, Any] = field(default_factory=dict)

    def cache_material(self) -> dict[str, Any]:
        """Exactly the identity used by the persistent sample cache.

        Required components: state, sample index, model, temperature, seed,
        prompt version.  Messages (which include the query/dialogue/question),
        max_tokens, slot and prompt hash make the key collision-proof.
        """
        return {
            "role": self.role,
            "state_hash": self.state_hash,
            "sample_idx": int(self.sample_idx),
            "sample_slot": self.sample_slot,
            "model": self.model,
            "temperature": float(self.temperature),
            "max_tokens": int(self.max_tokens),
            "seed": self.seed,
            "prompt_version": self.prompt_version,
            "prompt_sha256": self.prompt_sha256,
            "messages": self.messages,
        }

    def request_hash(self) -> str:
        return sha256_text(canonical_json(self.cache_material()))


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    provider: str
    latency_ms: float = 0.0
    request_id: str | None = None
    attempts: int = 1
    raw_finish_reason: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMClient(Protocol):
    async def generate(self, request: LLMRequest) -> LLMResponse: ...


def _word_count(text: str) -> int:
    return max(1, len(text.split()))


class MockLLM:
    """Deterministic in-process model for tests, dry-runs and load tests.

    Solver correctness is controlled by the completed-dialogue turn count:
    sample j is correct iff j < correct_by_turn[turn_count].  The default
    (5, 7, 8, 9, 10) makes every strict-gate node pass with n_post > n_pre and
    Delta-I >= eps_ig, so the full tree is realised for D_max <= 5.

    The mock predicates and `gold_by_query` are a test oracle held only inside
    this test double.  They are never put into agent-facing messages, and the
    production OpenAI client never sees `metadata`.
    """

    DEFAULT_CORRECT_BY_TURN = (5, 7, 8, 9, 10)

    def __init__(
        self,
        *,
        gold_by_query: dict[str, str] | None = None,
        gold_by_root_uid: dict[str, list[str]] | None = None,
        correct_by_turn: list[int] | tuple[int, ...] | None = None,
        screening_correct_by_turn: list[int] | tuple[int, ...] | None = None,
        suffix: str = "",
        subagent_direct: bool = True,
        identical_candidates: bool = False,
        record_calls: bool = False,
    ):
        self.gold_by_query = dict(gold_by_query or {})
        self.gold_by_root_uid = {
            str(k): [str(a) for a in (v or [])] for k, v in (gold_by_root_uid or {}).items()
        }
        self.correct_by_turn = (
            tuple(correct_by_turn) if correct_by_turn is not None else self.DEFAULT_CORRECT_BY_TURN
        )
        self.screening_correct_by_turn = (
            tuple(screening_correct_by_turn)
            if screening_correct_by_turn is not None
            else self.correct_by_turn
        )
        self.suffix = suffix
        self.subagent_direct = subagent_direct
        self.identical_candidates = identical_candidates
        self.record_calls = record_calls
        self.calls: list[dict[str, Any]] = []
        self.call_counts: Counter[str] = Counter()
        self.total_calls = 0

    def _record(self, request: LLMRequest, text: str, prompt_tokens: int, completion_tokens: int) -> LLMResponse:
        self.total_calls += 1
        self.call_counts[request.role] += 1
        request_id = f"mock-{self.total_calls}"
        if self.record_calls:
            self.calls.append(
                {
                    "role": request.role,
                    "sample_slot": request.sample_slot,
                    "sample_idx": request.sample_idx,
                    "model": request.model,
                    "seed": request.seed,
                    "text": text,
                    "meta": dict(request.metadata),
                    "messages": [dict(m) for m in request.messages],
                    "request_id": request_id,
                }
            )
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=request.model,
            provider="mock",
            latency_ms=0.0,
            request_id=request_id,
        )

    def _solver_answer(self, request: LLMRequest, query: str) -> str:
        turn_count = int(request.metadata.get("turn_count", 0))
        sample_idx = int(request.sample_idx)
        schedule = (
            self.screening_correct_by_turn if request.role == "screening" else self.correct_by_turn
        )
        idx = min(max(turn_count, 0), len(schedule) - 1)
        n_correct = int(schedule[idx])
        if sample_idx < n_correct:
            answer = self.gold_by_query.get(query, f"GOLD::{abs(stable_seed(0, query))}")
            return str(answer)
        return "INCORRECT"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        prompt_tokens = sum(_word_count(str(m.get("content", ""))) for m in request.messages)
        meta = request.metadata
        if request.role == "orchestrator":
            candidate_idx = int(meta.get("candidate_idx", 0))
            state_hash = str(meta.get("state_hash", ""))
            if self.identical_candidates:
                question = "What single missing verified fact resolves the task?"
            else:
                token = sha256_text(f"{state_hash}:{candidate_idx}:question:{self.suffix}")[:24]
                question = (
                    f"What exact verified fact is still missing from state {state_hash[:10]} "
                    f"for independent attempt {candidate_idx} ({token})?"
                )
            payload = {"question": question}
        elif request.role == "subagent":
            state_hash = str(meta.get("state_hash", ""))
            candidate_idx = int(meta.get("candidate_idx", 0))
            question = str(meta.get("question", ""))
            tool_step = int(meta.get("tool_step", 0))
            if not meta.get("force_final") and not self.subagent_direct and tool_step == 0:
                payload = {"action": "search", "query": question[:120], "top_k": 3}
            else:
                if self.identical_candidates:
                    answer = "Verified dossier (constant)."
                else:
                    token = sha256_text(
                        f"{state_hash}:{candidate_idx}:{question}:answer:{self.suffix}"
                    )[:28]
                    answer = f"Verified dossier {token}."
                payload = {"action": "answer", "answer": answer}

        elif request.role in {"solver", "screening"}:
            query = str(meta.get("query", ""))
            payload = {"answer": self._solver_answer(request, query)}
        elif request.role == "judge":
            root_uid = str(meta.get("root_uid", ""))
            answer = str(meta.get("answer", ""))
            golds = list(self.gold_by_root_uid.get(root_uid, []))
            correct = bool(golds) and any(
                normalize_answer(answer) == normalize_answer(g) for g in golds
            )
            payload = {"correct": bool(correct)}
        else:
            raise ValueError(f"mock does not know role {request.role!r}")
        text = json.dumps(payload, ensure_ascii=False)
        completion_tokens = _word_count(text)
        return self._record(request, text, prompt_tokens, completion_tokens)


class AsyncRateLimiter:
    """Simple async token bucket for requests-per-minute and optional TPM."""

    def __init__(self, requests_per_minute: int, tokens_per_minute: int | None = None):
        self.rpm = max(1, requests_per_minute)
        self.tpm = tokens_per_minute
        self._rp_capacity = float(self.rpm)
        self._rp_tokens = float(self.rpm)
        self._rp_rate = self.rpm / 60.0
        self._tp_tokens = float(tokens_per_minute or 0)
        self._tp_capacity = float(tokens_per_minute or 0)
        self._tp_rate = float(tokens_per_minute or 0) / 60.0
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, token_estimate: int = 0) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                dt = now - self._last
                self._last = now
                self._rp_tokens = min(self._rp_capacity, self._rp_tokens + dt * self._rp_rate)
                if self.tpm:
                    self._tp_tokens = min(self._tp_capacity, self._tp_tokens + dt * self._tp_rate)
                wait_rp = 0.0 if self._rp_tokens >= 1.0 else (1.0 - self._rp_tokens) / self._rp_rate
                wait_tp = 0.0
                if self.tpm:
                    need = min(float(token_estimate), self._tp_capacity)
                    wait_tp = (
                        0.0
                        if self._tp_tokens >= need
                        else (need - self._tp_tokens) / self._tp_rate
                    )
                if wait_rp <= 0.0 and wait_tp <= 0.0:
                    self._rp_tokens -= 1.0
                    if self.tpm:
                        self._tp_tokens = max(0.0, self._tp_tokens - float(token_estimate))
                    return
            await asyncio.sleep(min(0.25, max(0.005, max(wait_rp, wait_tp))))

    async def refund_tokens(self, reserved: int, actual: int) -> None:
        if not self.tpm:
            return
        async with self._lock:
            self._tp_tokens = min(self._tp_capacity, self._tp_tokens + max(0, reserved - actual))


def _estimate_tokens(messages: list[dict[str, str]]) -> int:
    # Deliberately conservative: ~3 chars per token instead of 4.
    return sum(len(str(m.get("content", ""))) for m in messages) // 3 + 8


class OpenAICompatibleClient:
    """Async OpenAI-compatible client for vLLM (A100) or hosted APIs."""

    def __init__(
        self,
        model_config: ModelConfig,
        llm_config: LLMConfig,
        *,
        rate_limiter: AsyncRateLimiter | None = None,
        api_key: str | None = None,
    ):
        if model_config.provider != "openai":
            raise ValueError("OpenAICompatibleClient requires provider=openai")
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("openai package is required for provider=openai") from exc
        key = api_key
        if key is None and model_config.api_key_env:
            key = os.environ.get(model_config.api_key_env)
        base_url = model_config.base_url
        local = bool(base_url) and any(
            host in base_url for host in ("localhost", "127.0.0.1", "0.0.0.0", "::1")
        )
        if not key and local:
            key = "EMPTY"
        if not key:
            raise RuntimeError(
                f"missing API key: export {model_config.api_key_env or 'OPENAI_API_KEY'}"
            )
        self.model_config = model_config
        self.llm_config = llm_config
        self.rate_limiter = rate_limiter
        self._client = AsyncOpenAI(
            api_key=key,
            base_url=base_url,
            timeout=model_config.timeout,
            max_retries=0,  # this wrapper owns retries/backoff/rate limits
        )
        self._semaphore = asyncio.Semaphore(llm_config.max_concurrency)

    async def close(self) -> None:
        try:
            await self._client.close()
        except Exception:  # pragma: no cover - best effort
            pass

    async def generate(self, request: LLMRequest) -> LLMResponse:
        last_error: Exception | None = None
        for attempt in range(1, self.model_config.max_retries + 2):
            token_estimate = _estimate_tokens(request.messages) + request.max_tokens
            if self.rate_limiter:
                await self.rate_limiter.acquire(token_estimate)
            started = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": request.model,
                    "messages": request.messages,
                    "temperature": request.temperature,
                    "max_tokens": request.max_tokens,
                    "top_p": self.model_config.top_p,
                }
                if request.seed is not None:
                    kwargs["seed"] = int(request.seed)
                if self.model_config.response_format_json:
                    kwargs["response_format"] = {"type": "json_object"}
                if self.model_config.extra_body:
                    kwargs["extra_body"] = self.model_config.extra_body
                async with self._semaphore:
                    completion = await self._client.chat.completions.create(**kwargs)
                choice = completion.choices[0]
                text = choice.message.content or ""
                usage = completion.usage
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                if prompt_tokens == 0:
                    prompt_tokens = _estimate_tokens(request.messages)
                if completion_tokens == 0:
                    completion_tokens = max(1, len(text) // 3)
                if self.rate_limiter:
                    await self.rate_limiter.refund_tokens(
                        token_estimate, prompt_tokens + completion_tokens
                    )
                return LLMResponse(
                    text=text,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    model=str(getattr(completion, "model", request.model) or request.model),
                    provider="openai",
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    request_id=str(getattr(completion, "id", "") or "") or None,
                    attempts=attempt,
                    raw_finish_reason=getattr(choice, "finish_reason", None),
                )
            except asyncio.CancelledError:
                if self.rate_limiter:
                    await self.rate_limiter.refund_tokens(token_estimate, 0)
                raise
            except Exception as exc:  # retry only transient/API failures
                if self.rate_limiter:
                    await self.rate_limiter.refund_tokens(token_estimate, 0)
                last_error = exc
                status = getattr(exc, "status_code", None)
                name = exc.__class__.__name__.lower()
                transient = (
                    status in {408, 409, 425, 429}
                    or (isinstance(status, int) and status >= 500)
                    or any(
                        key in name
                        for key in ("timeout", "connection", "ratelimit", "internalserver")
                    )
                )
                if not transient or attempt > self.model_config.max_retries:
                    raise
                retry_after = None
                response = getattr(exc, "response", None)
                headers = getattr(response, "headers", None)
                if headers is not None:
                    try:
                        retry_after = float(headers.get("retry-after"))
                    except (TypeError, ValueError):
                        retry_after = None
                delay = min(
                    self.llm_config.backoff_max_seconds,
                    self.llm_config.backoff_base_seconds * (2 ** (attempt - 1)),
                )
                if retry_after is not None:
                    delay = max(delay, min(retry_after, self.llm_config.backoff_max_seconds))
                delay *= random.uniform(0.75, 1.25)
                await asyncio.sleep(delay)
        raise RuntimeError(f"LLM call failed after retries: {last_error}")


def build_client(
    model_config: ModelConfig,
    llm_config: LLMConfig,
    *,
    mock_llm: MockLLM | None = None,
    rate_limiter: AsyncRateLimiter | None = None,
):
    if model_config.provider == "mock":
        if mock_llm is None:
            raise ValueError("mock provider needs a MockLLM instance")
        return mock_llm
    return OpenAICompatibleClient(
        model_config, llm_config, rate_limiter=rate_limiter
    )
