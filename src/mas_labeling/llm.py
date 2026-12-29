"""LLM request/response types, deterministic mock, and async OpenAI client.

The labeling controller never loads the model in-process.  On an A100 host it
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
            if self.identical_candidates:
                answer = "Verified dossier (constant)."
            else:
                token = sha256_text(
                    f"{state_hash}:{candidate_idx}:{question}:answer:{self.suffix}"
                )[:28]
                answer = f"Verified dossier {token}."
            payload = {"answer": answer}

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


@dataclass(frozen=True)
class ResolvedEndpoint:
    """One concrete OpenAI-compatible replica URL with its auth/limit policy."""

    base_url: str
    api_key: str = field(repr=False)
    max_concurrency: int
    name: str | None = None
    api_key_env: str | None = None
    verify_ssl: bool = True
    ca_bundle: str | None = None


_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal"}


def _is_local_url(base_url: str) -> bool:
    from urllib.parse import urlparse

    try:
        host = (urlparse(base_url).hostname or "").lower()
    except ValueError:
        return False
    return host in _LOCAL_HOSTS or host.startswith("127.")


def resolve_model_endpoints(
    model_config: ModelConfig,
    llm_config: LLMConfig,
    *,
    api_key: str | None = None,
) -> list[ResolvedEndpoint]:
    """Resolve a role's endpoint pool.

    Precedence: model.endpoint (named registry entry) > model.base_urls >
    model.base_url > llm.default_endpoint > llm.endpoints[...].  The named
    endpoint registry is the recommended configuration; legacy single-URL
    model configs keep working unchanged.
    """
    urls: list[str] = []
    key_env: str | None = model_config.api_key_env
    max_concurrency = int(llm_config.max_concurrency)
    endpoint_name: str | None = None
    endpoint_cfg = None

    if model_config.endpoint is not None:
        endpoint_name = model_config.endpoint
        endpoint_cfg = llm_config.endpoints.get(endpoint_name)
        if endpoint_cfg is None:
            raise ValueError(
                f"model endpoint {endpoint_name!r} is not defined in llm.endpoints"
            )
    elif model_config.base_urls:
        urls = list(model_config.base_urls)
    elif model_config.base_url:
        urls = [model_config.base_url]
    elif llm_config.default_endpoint is not None:
        endpoint_name = llm_config.default_endpoint
        endpoint_cfg = llm_config.endpoints.get(endpoint_name)
        if endpoint_cfg is None:
            raise ValueError(
                f"llm.default_endpoint={endpoint_name!r} is not defined in llm.endpoints"
            )

    verify_ssl = True
    ca_bundle: str | None = None
    if endpoint_cfg is not None:
        urls = list(endpoint_cfg.base_urls)
        if endpoint_cfg.api_key_env is not None:
            key_env = endpoint_cfg.api_key_env
        if endpoint_cfg.max_concurrency is not None:
            max_concurrency = int(endpoint_cfg.max_concurrency)
        verify_ssl = bool(endpoint_cfg.verify_ssl)
        ca_bundle = endpoint_cfg.ca_bundle or None

    env_name = key_env or "OPENAI_API_KEY"
    fallback_key = api_key if api_key is not None else os.environ.get(env_name)
    if not urls:
        if not fallback_key:
            raise RuntimeError(f"missing API key: export {env_name}")
        raise ValueError(
            f"model {model_config.model!r} has no base URL: configure "
            "llm.endpoints + llm.default_endpoint (or models.<role>.endpoint / base_urls)"
        )

    deduped: list[str] = []
    for url in urls:
        cleaned = str(url).strip().rstrip("/")
        if cleaned and cleaned not in deduped:
            deduped.append(cleaned)
    resolved: list[ResolvedEndpoint] = []
    for url in deduped:
        key = api_key if api_key is not None else os.environ.get(env_name)
        if not key and _is_local_url(url):
            key = "EMPTY"
        if not key:
            raise RuntimeError(f"missing API key: export {env_name}")
        resolved.append(
            ResolvedEndpoint(
                base_url=url,
                api_key=key,
                max_concurrency=max(1, max_concurrency),
                name=endpoint_name,
                api_key_env=key_env,
                verify_ssl=verify_ssl,
                ca_bundle=ca_bundle,
            )
        )
    return resolved


def _model_names_match(expected: str, served: str) -> bool:
    left = str(expected or "").strip().lower()
    right = str(served or "").strip().lower()
    if not left or not right:
        return False
    if left == right:
        return True
    return left.rsplit("/", 1)[-1] == right.rsplit("/", 1)[-1]


def probe_endpoint(
    base_url: str,
    api_key: str,
    *,
    timeout: float = 10.0,
    verify_ssl: bool = True,
    ca_bundle: str | None = None,
    served_model: str | None = None,
) -> dict[str, Any]:
    """GET {base_url}/models and return health, latency and served model ids."""
    import json as _json
    import ssl
    import time as _time
    import urllib.error
    import urllib.request

    ssl_context = None
    if ca_bundle:
        ctx = ssl.create_default_context()
        ctx.load_verify_locations(cafile=ca_bundle)
        ssl_context = ctx
    elif not verify_ssl:
        ssl_context = ssl._create_unverified_context()

    url = str(base_url).rstrip("/") + "/models"
    started = _time.perf_counter()
    result: dict[str, Any] = {
        "base_url": str(base_url).rstrip("/"),
        "ok": False,
        "status_code": None,
        "latency_ms": None,
        "served_models": [],
        "error": None,
    }
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=ssl_context) as response:
            status = int(getattr(response, "status", 200))
            body = response.read().decode("utf-8", errors="replace")
        result["status_code"] = status
        result["latency_ms"] = round((_time.perf_counter() - started) * 1000.0, 2)
        try:
            payload = _json.loads(body)
        except ValueError as exc:
            result["error"] = f"invalid JSON from {url}: {exc}"
            return result
        data = payload.get("data") if isinstance(payload, dict) else None
        served: list[str] = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("id") is not None:
                    served.append(str(item["id"]))
        result["served_models"] = served
        result["ok"] = 200 <= status < 300
        if result["ok"] and not served:
            result["error"] = f"{url} returned no model ids"
    except urllib.error.HTTPError as exc:
        result["status_code"] = int(exc.code)
        result["latency_ms"] = round((_time.perf_counter() - started) * 1000.0, 2)
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:  # pragma: no cover - best effort
            detail = ""
        result["error"] = f"HTTP {exc.code} from {url}" + (f": {detail}" if detail else "")
    except Exception as exc:
        result["latency_ms"] = round((_time.perf_counter() - started) * 1000.0, 2)
        result["error"] = f"{exc.__class__.__name__}: {exc}"
    return result


def check_config_endpoints(config: Any, *, timeout: float = 10.0) -> dict[str, Any]:
    """Preflight every replica URL of a LabelingConfig's openai roles."""
    from concurrent.futures import ThreadPoolExecutor

    roles_info: dict[str, Any] = {}
    targets: dict[tuple[str, str], dict[str, Any]] = {}
    errors: list[str] = []
    for role in ("orchestrator", "subagent", "solver", "screening", "judge"):
        mc = config.model_for(role)
        if mc.provider == "mock":
            roles_info[role] = {"provider": "mock", "model": mc.model}
            continue
        try:
            endpoints = resolve_model_endpoints(mc, config.llm)
        except Exception as exc:
            roles_info[role] = {
                "provider": mc.provider,
                "model": mc.model,
                "error": str(exc),
            }
            errors.append(f"{role}: {exc}")
            continue
        roles_info[role] = {
            "provider": mc.provider,
            "model": mc.model,
            "endpoints": [ep.base_url for ep in endpoints],
        }
        for ep in endpoints:
            key = (ep.base_url, ep.api_key)
            target = targets.get(key)
            if target is None:
                target = {
                    "base_url": ep.base_url,
                    "api_key": ep.api_key,
                    "roles": [],
                    "role_models": {},
                    "expected_models": set(),
                    "verify_ssl": bool(getattr(ep, "verify_ssl", True)),
                    "ca_bundle": getattr(ep, "ca_bundle", None) or None,
                }
                targets[key] = target
            target["roles"].append(role)
            target["role_models"][role] = mc.model
            target["expected_models"].add(mc.model)

    default_model = config.models.default.model
    cascade_mode = getattr(getattr(config, "cascade", None), "mode", "off")
    core_roles = {"orchestrator", "subagent", "solver", "judge"}
    results: list[dict[str, Any]] = []

    def _checked_models(target: dict[str, Any]) -> list[str]:
        expected_models = sorted(target["expected_models"])
        if cascade_mode == "screen":
            return expected_models
        core_models = sorted(
            {
                model
                for role, model in target["role_models"].items()
                if role in core_roles
            }
        )
        # On an endpoint shared with active core roles, an unused screening
        # model (or the screening placeholder when cascade.mode == "off") must
        # not fail preflight.  A screening-only endpoint is still checked so
        # operators can validate it before enabling the cascade.
        return core_models or expected_models

    def _probe(target: dict[str, Any]) -> dict[str, Any]:
        probed = probe_endpoint(target["base_url"], target["api_key"], timeout=timeout,
                              verify_ssl=target.get("verify_ssl", True),
                              ca_bundle=target.get("ca_bundle"))
        expected_models = sorted(target["expected_models"])
        check_models = _checked_models(target)
        model_match = bool(probed["served_models"]) and all(
            any(_model_names_match(model, served) for served in probed["served_models"])
            for model in check_models
        )
        probed.update(
            {
                "roles": sorted(target["roles"]),
                "expected_models": expected_models,
                "checked_models": check_models,
                "model_match": model_match,
            }
        )
        return probed

    if targets:
        with ThreadPoolExecutor(max_workers=min(16, len(targets))) as pool:
            results = list(pool.map(_probe, targets.values()))
        results.sort(key=lambda item: item["base_url"])
    ok = not errors and all(row["ok"] and row["model_match"] for row in results)
    return {
        "ok": ok,
        "default_model": default_model,
        "roles": roles_info,
        "endpoints": results,
        "errors": errors,
    }


class _EndpointState:
    def __init__(self, spec: ResolvedEndpoint, *, timeout: float):
        from openai import AsyncOpenAI

        import httpx

        self.spec = spec
        verify = spec.ca_bundle if spec.ca_bundle else (False if not spec.verify_ssl else True)
        http_client = httpx.AsyncClient(verify=verify)
        self.client = AsyncOpenAI(
            api_key=spec.api_key,
            base_url=spec.base_url,
            timeout=timeout,
            max_retries=0,  # wrapper owns retries/backoff/rate limits/failover
            http_client=http_client,
        )
        self.semaphore = asyncio.Semaphore(spec.max_concurrency)
        self.inflight = 0
        self.requests = 0
        self.failures = 0


class EndpointPool:
    """Shared pool of OpenAI-compatible replicas.

    Routing is least-inflight with round-robin tie-breaking across replicas.
    Each replica has its own AsyncOpenAI connection and concurrency semaphore;
    the pool can be shared by several role clients so per-endpoint limits are
    enforced across roles.
    """

    def __init__(self, endpoints: list[ResolvedEndpoint], *, timeout: float = 180.0):
        if not endpoints:
            raise ValueError("EndpointPool requires at least one endpoint")
        self._states = [_EndpointState(ep, timeout=timeout) for ep in endpoints]
        self._rr = 0

    @property
    def states(self) -> list[_EndpointState]:
        return list(self._states)

    def endpoint_stats(self) -> list[dict[str, Any]]:
        return [
            {
                "base_url": state.spec.base_url,
                "name": state.spec.name,
                "max_concurrency": state.spec.max_concurrency,
                "inflight": state.inflight,
                "requests": state.requests,
                "failures": state.failures,
            }
            for state in self._states
        ]

    def select(self, *, exclude: set[int] | None = None) -> int:
        n = len(self._states)
        excluded = exclude or set()
        candidates = [i for i in range(n) if i not in excluded]
        if not candidates:
            candidates = list(range(n))
        start = self._rr % n
        ordered = [(start + offset) % n for offset in range(n)]
        ordered = [i for i in ordered if i in candidates]
        min_inflight = min(self._states[i].inflight for i in ordered)
        for i in ordered:
            if self._states[i].inflight == min_inflight:
                self._rr = (i + 1) % n
                return i
        return ordered[0]

    async def create(self, endpoint_idx: int, kwargs: dict[str, Any]) -> Any:
        state = self._states[endpoint_idx]
        async with state.semaphore:
            state.inflight += 1
            state.requests += 1
            try:
                return await state.client.chat.completions.create(**kwargs)
            except asyncio.CancelledError:
                raise
            except Exception:
                state.failures += 1
                raise
            finally:
                state.inflight -= 1

    async def close(self) -> None:
        for state in self._states:
            try:
                await state.client.close()
            except Exception:  # pragma: no cover - best effort
                pass


class OpenAICompatibleClient:
    """Async OpenAI-compatible client for vLLM (A100) or hosted APIs.

    With multiple endpoints it routes each call to the least-inflight replica
    and retries transient failures on a different replica.  The cache key in
    `LLMRequest` is endpoint-independent, so failover never changes traces.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        llm_config: LLMConfig,
        *,
        rate_limiter: AsyncRateLimiter | None = None,
        api_key: str | None = None,
        endpoint_pool: EndpointPool | None = None,
    ):
        if model_config.provider != "openai":
            raise ValueError("OpenAICompatibleClient requires provider=openai")
        try:
            import openai  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("openai package is required for provider=openai") from exc
        self.model_config = model_config
        self.llm_config = llm_config
        self.rate_limiter = rate_limiter
        if endpoint_pool is None:
            endpoints = resolve_model_endpoints(model_config, llm_config, api_key=api_key)
            endpoint_pool = EndpointPool(endpoints, timeout=model_config.timeout)
            self._owns_pool = True
        else:
            self._owns_pool = False
        self._pool = endpoint_pool

    @property
    def endpoint_stats(self) -> list[dict[str, Any]]:
        return self._pool.endpoint_stats()

    async def close(self) -> None:
        if self._owns_pool:
            await self._pool.close()

    async def generate(self, request: LLMRequest) -> LLMResponse:
        last_error: Exception | None = None
        max_attempts = self.model_config.max_retries + 1
        last_failed: int | None = None
        for attempt in range(1, max_attempts + 1):
            token_estimate = _estimate_tokens(request.messages) + request.max_tokens
            if self.rate_limiter:
                await self.rate_limiter.acquire(token_estimate)
            started = time.perf_counter()
            endpoint_idx = self._pool.select(
                exclude={last_failed} if last_failed is not None else None
            )
            try:
                kwargs: dict[str, Any] = {
                    "model": request.model,
                    "messages": request.messages,
                    "temperature": request.temperature,
                    "max_tokens": request.max_tokens,
                    "top_p": self.model_config.top_p,
                    "timeout": self.model_config.timeout,
                }
                if request.seed is not None:
                    kwargs["seed"] = int(request.seed)
                if self.model_config.response_format_json:
                    kwargs["response_format"] = {"type": "json_object"}
                if self.model_config.extra_body:
                    kwargs["extra_body"] = self.model_config.extra_body
                completion = await self._pool.create(endpoint_idx, kwargs)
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
                last_failed = endpoint_idx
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
                if not transient or attempt >= max_attempts:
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
    endpoint_pool: EndpointPool | None = None,
):
    if model_config.provider == "mock":
        if mock_llm is None:
            raise ValueError("mock provider needs a MockLLM instance")
        return mock_llm
    return OpenAICompatibleClient(
        model_config,
        llm_config,
        rate_limiter=rate_limiter,
        endpoint_pool=endpoint_pool,
    )
