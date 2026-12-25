"""Evaluation LLM client routing (mock or OpenAI-compatible per role/method).

Evaluation never opens the labeling database.  Clients are keyed by the
resolved model configuration so methods that share a checkpoint reuse one
connection; a single rate limiter is shared across roles.
"""
from __future__ import annotations

from typing import Any

from ..config import LLMConfig, ModelConfig
from ..llm import AsyncRateLimiter, LLMRequest, LLMResponse, OpenAICompatibleClient
from ..utils import sha256_json
from .config import EvalConfig, EvalModelConfig, MethodSpec


def effective_temperature(model_cfg: EvalModelConfig, config: EvalConfig) -> float:
    return float(model_cfg.temperature) if model_cfg.temperature > 0.0 else float(config.run.temperature)


class EvalClientPool:
    def __init__(self, config: EvalConfig, *, mock_llm: Any | None = None):
        self.config = config
        self.mock_llm = mock_llm
        self.rate_limiter = AsyncRateLimiter(config.run.requests_per_minute)
        self.llm_config = LLMConfig(
            max_concurrency=config.run.max_concurrency,
            role_concurrency={
                "orchestrator": config.run.max_concurrency,
                "subagent": config.run.max_concurrency,
                "direct": config.run.max_concurrency,
                "judge": config.run.max_concurrency,
            },
            requests_per_minute=config.run.requests_per_minute,
        )
        self._clients: dict[str, Any] = {}

    def model_for(self, method: MethodSpec, role: str) -> EvalModelConfig:
        if role == "direct":
            return self.config.models.for_role("direct")
        if role == "orchestrator":
            return method.orchestrator_model or self.config.models.for_role("orchestrator")
        if role == "subagent":
            return method.subagent_model or self.config.models.for_role("subagent")
        if role == "judge":
            # The judge uses the same model as the orchestrator/subagent when
            # no explicit judge model is configured.
            return self.config.models.for_role("judge")
        raise ValueError(f"unknown eval role {role!r}")

    def cost_of(
        self, method: MethodSpec, role: str, prompt_tokens: int, completion_tokens: int
    ) -> float:
        mc = self.model_for(method, role)
        return (
            prompt_tokens / 1_000_000.0 * mc.input_usd_per_mtok
            + completion_tokens / 1_000_000.0 * mc.output_usd_per_mtok
        )

    @staticmethod
    def _to_model_config(mc: EvalModelConfig) -> ModelConfig:
        return ModelConfig(
            provider=mc.provider,
            model=mc.model,
            base_url=mc.base_url,
            api_key_env=mc.api_key_env,
            max_tokens=mc.max_tokens,
            timeout=mc.timeout,
            max_retries=mc.max_retries,
            top_p=mc.top_p,
            response_format_json=mc.response_format_json,
            input_usd_per_mtok=mc.input_usd_per_mtok,
            output_usd_per_mtok=mc.output_usd_per_mtok,
            extra_body=mc.extra_body,
        )

    async def generate(
        self, role: str, request: LLMRequest, method: MethodSpec
    ) -> LLMResponse:
        mc = self.model_for(method, role)
        if mc.provider == "mock":
            if self.mock_llm is None:
                raise RuntimeError("mock provider requested but no EvalMockLLM was configured")
            return await self.mock_llm.generate(request)
        key = sha256_json({"role": role, "model": mc.model_dump(mode="json")})
        client = self._clients.get(key)
        if client is None:
            client = OpenAICompatibleClient(
                self._to_model_config(mc),
                self.llm_config,
                rate_limiter=self.rate_limiter,
            )
            self._clients[key] = client
        return await client.generate(request)

    async def close(self) -> None:
        for client in self._clients.values():
            close = getattr(client, "close", None)
            if close is not None:
                await close()
        self._clients.clear()

    def models_manifest(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for method in self.config.methods:
            entry: dict[str, Any] = {}
            for role in ("orchestrator", "subagent", "direct", "judge"):
                mc = self.model_for(method, role)
                entry[role] = {
                    "provider": mc.provider,
                    "model": mc.model,
                    "base_url": mc.base_url,
                    "max_tokens": mc.max_tokens,
                }
            out[method.name] = entry
        return out
