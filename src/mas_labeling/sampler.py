"""Cached, budgeted, rate-limited async LLM sampling layer.

Every sample goes through here:
  * persistent cache keyed by state, sample index, model, temperature, seed,
    prompt version (+ messages), so a killed run resumes with zero repeated
    completed calls;
  * atomic token/$ reservation in SQLite before a live call and reconciliation
    afterwards (a cached call costs nothing and skips reservation);
  * per-role concurrency limits and a shared RPM/TPM token bucket;
  * bounded JSON-format retries with distinct cache slots.
"""
from __future__ import annotations

import asyncio
import os
import socket
import uuid
from collections import Counter
from dataclasses import replace
from typing import Any, Callable

from .config import LabelingConfig, ModelConfig
from .llm import (
    AsyncRateLimiter,
    EndpointPool,
    LLMRequest,
    LLMResponse,
    MockLLM,
    build_client,
    resolve_model_endpoints,
)
from .storage import Storage
from .utils import parse_json_object


class BudgetExhausted(RuntimeError):
    """A run-level token or USD cap prevented a live LLM call."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class FormatError(RuntimeError):
    """A model repeatedly returned non-JSON / schema-invalid content."""


def _estimate_input_tokens(messages: list[dict[str, str]]) -> int:
    return sum(len(str(m.get("content", ""))) for m in messages) // 3 + 16


class ClientPool:
    """Lazily built per-role clients sharing one rate limiter on A100."""

    ROLES = ("orchestrator", "subagent", "solver", "screening", "judge")

    def __init__(self, config: LabelingConfig, *, mock_llm: MockLLM | None = None):
        self.config = config
        self.rate_limiter = AsyncRateLimiter(
            config.llm.requests_per_minute, config.llm.tokens_per_minute
        )
        self._clients: dict[str, Any] = {}
        self._owns_client: dict[str, bool] = {}
        self._pools: dict[tuple[Any, ...], EndpointPool] = {}
        for role in self.ROLES:
            model_cfg = config.model_for(role)
            if model_cfg.provider == "mock":
                client = build_client(
                    model_cfg,
                    config.llm,
                    mock_llm=mock_llm,
                    rate_limiter=None,
                )
            else:
                endpoints = resolve_model_endpoints(model_cfg, config.llm)
                pool_key = tuple(
                    (ep.base_url, ep.api_key, ep.max_concurrency) for ep in endpoints
                )
                endpoint_pool = self._pools.get(pool_key)
                if endpoint_pool is None:
                    endpoint_pool = EndpointPool(endpoints, timeout=model_cfg.timeout)
                    self._pools[pool_key] = endpoint_pool
                client = build_client(
                    model_cfg,
                    config.llm,
                    mock_llm=mock_llm,
                    rate_limiter=self.rate_limiter,
                    endpoint_pool=endpoint_pool,
                )
            self._clients[role] = client
            self._owns_client[role] = model_cfg.provider != "mock"
        self.model_configs: dict[str, ModelConfig] = {
            role: config.model_for(role) for role in self.ROLES
        }

    async def generate(self, role: str, request: LLMRequest) -> LLMResponse:
        return await self._clients[role].generate(request)

    async def close(self) -> None:
        seen: set[int] = set()
        for role, client in self._clients.items():
            if not self._owns_client.get(role):
                continue
            if id(client) in seen:
                continue
            seen.add(id(client))
            close = getattr(client, "close", None)
            if close is not None:
                await close()
        for pool in self._pools.values():
            await pool.close()
        self._pools.clear()


class Sampler:
    def __init__(
        self,
        config: LabelingConfig,
        storage: Storage,
        pool: ClientPool,
        *,
        format_retries: int | None = None,
    ):
        self.config = config
        self.storage = storage
        self.pool = pool
        self.format_retries = (
            config.llm.format_retries if format_retries is None else format_retries
        )
        self.live_calls = 0
        self.cache_hits = 0
        # Per-node counters make cache/live accounting exact even when several
        # roots/nodes interleave concurrently on the shared sampler.
        self._node_live: Counter[tuple[str, str]] = Counter()
        self._node_cache: Counter[tuple[str, str]] = Counter()
        self._role_semaphores: dict[str, asyncio.Semaphore] = {}
        for role in ClientPool.ROLES:
            limit = config.llm.role_concurrency.get(role, config.llm.max_concurrency)
            self._role_semaphores[role] = asyncio.Semaphore(max(1, int(limit)))

    def snapshot(self) -> dict[str, int]:
        return {"live_calls": self.live_calls, "cache_hits": self.cache_hits}

    def reset_node_counters(self, root_uid: str, node_id: str) -> None:
        key = (root_uid, node_id)
        self._node_live[key] = 0
        self._node_cache[key] = 0

    def node_counters(self, root_uid: str, node_id: str) -> dict[str, int]:
        key = (root_uid, node_id)
        return {
            "live_calls": int(self._node_live.get(key, 0)),
            "cache_hits": int(self._node_cache.get(key, 0)),
        }

    def _cost_of(self, role: str, prompt_tokens: int, completion_tokens: int) -> float:
        mc = self.config.model_for(role)
        return (
            prompt_tokens / 1_000_000.0 * mc.input_usd_per_mtok
            + completion_tokens / 1_000_000.0 * mc.output_usd_per_mtok
        )

    async def generate(
        self,
        request: LLMRequest,
        *,
        root_uid: str,
        node_id: str,
    ) -> tuple[LLMResponse, bool]:
        cache_key = request.request_hash()
        cached = self.storage.get_llm_cache(cache_key)
        if cached is not None:
            self.cache_hits += 1
            self._node_cache[(root_uid, node_id)] += 1
            response = LLMResponse(
                text=cached["text"],
                prompt_tokens=int(cached["prompt_tokens"]),
                completion_tokens=int(cached["completion_tokens"]),
                model=str(cached["model"]),
                provider=str(cached["provider"]),
                latency_ms=0.0,
                request_id="cache-hit",
                attempts=0,
            )
            return response, True

        model_cfg = self.config.model_for(request.role)
        est_in = _estimate_input_tokens(request.messages)
        est_total_tokens = int((est_in + request.max_tokens + 8) * 1.2) + 1
        est_usd = (
            est_in / 1_000_000.0 * model_cfg.input_usd_per_mtok
            + request.max_tokens / 1_000_000.0 * model_cfg.output_usd_per_mtok
        )
        need_ledger = (
            self.config.run.max_labeling_tokens is not None
            or self.config.run.max_labeling_usd is not None
            or est_usd > 0.0
        )
        reservation_id: str | None = None
        if need_ledger:
            reservation_id = f"{root_uid}:{node_id}:{request.role}:{uuid.uuid4().hex}"
            ok, reason = self.storage.reserve_cost(
                reservation_id=reservation_id,
                tokens=est_total_tokens,
                usd=est_usd,
                token_cap=self.config.run.max_labeling_tokens,
                usd_cap=self.config.run.max_labeling_usd,
                owner=f"sampler@pid{os.getpid()}@host{socket.gethostname()}",
            )
            if not ok:
                raise BudgetExhausted(reason)

        try:
            async with self._role_semaphores[request.role]:
                response = await self.pool.generate(request.role, request)
        except BaseException:
            if reservation_id is not None:
                self.storage.release_cost(reservation_id)
            raise

        actual_tokens = response.prompt_tokens + response.completion_tokens
        actual_usd = self._cost_of(
            request.role, response.prompt_tokens, response.completion_tokens
        )
        self.storage.record_llm_success(
            cache={
                "cache_key": cache_key,
                "role": request.role,
                "model": request.model,
                "prompt_version": request.prompt_version,
                "state_hash": request.state_hash,
                "sample_slot": request.sample_slot,
                "sample_idx": request.sample_idx,
                "request_hash": cache_key,
                "text": response.text,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "provider": response.provider,
            },
            call={
                "root_uid": root_uid,
                "node_id": node_id,
                "role": request.role,
                "model": response.model or request.model,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "cost_usd": actual_usd,
                "latency_ms": response.latency_ms,
                "request_id": response.request_id,
            },
            cost=(
                {
                    "reservation_id": reservation_id,
                    "actual_tokens": actual_tokens,
                    "actual_usd": actual_usd,
                }
                if reservation_id is not None
                else None
            ),
        )
        if model_cfg.provider == "mock":
            # Models in a mock run have zero configured prices unless explicitly
            # set; record call cost from config prices (kept above).
            pass
        self.live_calls += 1
        self._node_live[(root_uid, node_id)] += 1
        return response, False

    async def generate_json(
        self,
        request: LLMRequest,
        *,
        root_uid: str,
        node_id: str,
        validator: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Call the model and parse a JSON object, retrying format failures.

        Format retries use a distinct `sample_slot` suffix, so a valid response
        and an invalid first attempt never collide in the cache.
        """
        last_error: Exception | None = None
        for attempt in range(self.format_retries + 1):
            req = request
            if attempt > 0:
                req = replace(
                    request,
                    sample_slot=f"{request.sample_slot}:fmt{attempt}",
                    metadata={**request.metadata, "format_attempt": attempt},
                )
            response, _cached = await self.generate(req, root_uid=root_uid, node_id=node_id)
            try:
                payload = parse_json_object(response.text)
                if validator is not None:
                    validator(payload)
                return payload, response
            except ValueError as exc:
                last_error = exc
                if attempt >= self.format_retries:
                    break
        raise FormatError(str(last_error) if last_error else "invalid JSON response")
