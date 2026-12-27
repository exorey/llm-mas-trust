"""LLM judge: async correctness verdicts for solver/subagent answers.

The judge is an LLM call like any other: it goes through the sampler
(cache, budget reservation, retries, role concurrency) with role "judge".
The gold answers appear only inside the judge request messages; no solver
prompt, export, cache key or record ever contains them.

The verdict for a given (root_uid, gold_digest, answer, model,
temperature, max_tokens, prompt_version) is computed once and cached in
memory, so a killed run resumes without repeated live judge calls.
"""
from __future__ import annotations

from typing import Any

from .llm import LLMRequest
from .roles import PromptRegistry, judge_messages
from .scorer import GoldRecord, ScoreResult
from .utils import parse_json_object, sha256_json

JUDGE_PROMPT_VERSION = "judge_v1"
JUDGE_MAX_TOKENS = 64
JUDGE_TEMPERATURE = 0.0
JUDGE_SCORER_VERSION = "llm-judge-v1"


def _resolve_judge_settings(config: Any | None) -> tuple[str, int, float, bool]:
    """Return (model, max_tokens, temperature, explicit_judge_config)."""
    if config is None:
        return "mock-70b", JUDGE_MAX_TOKENS, JUDGE_TEMPERATURE, False
    model_for = getattr(config, "model_for", None)
    if callable(model_for):
        model_cfg = model_for("judge")
    else:
        # Eval-style config (EvalConfig): resolve through models.for_role.
        models_cfg = getattr(config, "models", None)
        if models_cfg is None or not callable(getattr(models_cfg, "for_role", None)):
            raise TypeError("unsupported config for judge model resolution")
        model_cfg = models_cfg.for_role("judge")
    models_cfg = getattr(config, "models", None)
    explicit_judge = bool(
        models_cfg is not None and getattr(models_cfg, "judge", None) is not None
    )
    if explicit_judge:
        max_tokens = int(model_cfg.max_tokens)
        temp_value = getattr(model_cfg, "temperature", None)
        temperature = JUDGE_TEMPERATURE if temp_value is None else float(temp_value)
    else:
        # Same model as orchestrator/subagent, but deterministic judge decoding
        # defaults (64 tokens, temperature 0) unless models.judge is explicit.
        max_tokens = JUDGE_MAX_TOKENS
        temperature = JUDGE_TEMPERATURE
    return model_cfg.model, max_tokens, temperature, explicit_judge

# Maximum JSON parse/validation attempts for the caller-backed (eval) path.
_JUDGE_CALL_ATTEMPTS = 3


def validate_judge_payload(obj: Any) -> None:
    if not isinstance(obj, dict) or set(obj) != {"correct"}:
        raise ValueError("judge must return exactly {'correct': ...}")
    if not isinstance(obj["correct"], bool):
        raise ValueError("judge 'correct' must be a boolean")


class LLMJudgeScorer:
    """Async judge scorer producing the same ScoreResult contract as Scorer."""

    version = JUDGE_SCORER_VERSION

    def __init__(
        self,
        *,
        gold: dict[str, GoldRecord],
        query_by_root: dict[str, str] | None = None,
        sampler: Any | None = None,
        caller: Any | None = None,
        prompts: PromptRegistry | None = None,
        config: Any | None = None,
    ):
        self._gold = dict(gold)
        self._gold_hashes = {
            uid: sha256_json(list(rec.answers)) for uid, rec in self._gold.items()
        }
        self._verdicts: dict[tuple[str, str, str, str, float, int, str], bool] = {}
        self._queries = dict(query_by_root or {})
        self._sampler = sampler
        self._caller = caller
        self._prompts = prompts if prompts is not None else PromptRegistry.load_default()
        self._model, self._max_tokens, self._temperature, self._explicit_judge = (
            _resolve_judge_settings(config)
        )

    # ------------------------------------------------------------------ api
    async def score_async(
        self,
        root_uid: str,
        answer: str | None,
        *,
        query: str | None = None,
        node_id: str | None = None,
    ) -> ScoreResult:
        if root_uid not in self._gold:
            raise KeyError(f"no gold record for {root_uid!r}")
        if answer is None or not str(answer).strip():
            return ScoreResult(0, False, True, self.version)
        gold = self._gold[root_uid]
        gold_digest = self._gold_hashes[root_uid]
        answer_text = str(answer)
        if query is None:
            query = self._queries.get(root_uid, "")
        # Dedicated judge cache key: (root_uid, gold_digest, answer, model,
        # temperature, max_tokens, prompt_version).
        key = (
            root_uid,
            gold_digest,
            answer_text,
            self._model,
            self._temperature,
            self._max_tokens,
            JUDGE_PROMPT_VERSION,
        )
        cached = self._verdicts.get(key)
        if cached is not None:
            return ScoreResult(int(cached), bool(cached), False, self.version)
        messages = judge_messages(
            query=query,
            answer=answer_text,
            gold_answers=list(gold.answers),
            prompts=self._prompts,
        )
        state_hash = sha256_json(["judge", root_uid, answer_text])
        request = LLMRequest(
            role="judge",
            messages=messages,
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            sample_slot="judge",
            sample_idx=0,
            prompt_version=JUDGE_PROMPT_VERSION,
            prompt_sha256=self._prompts.judge.sha256,
            state_hash=state_hash,
            metadata={"root_uid": root_uid, "answer": answer_text},
        )
        payload = await self._judge_call(request, root_uid=root_uid, node_id=node_id)
        correct = bool(payload["correct"])
        self._verdicts[key] = correct
        return ScoreResult(int(correct), correct, False, self.version)

    # ------------------------------------------------------------- internals
    async def _judge_call(
        self,
        request: LLMRequest,
        *,
        root_uid: str,
        node_id: str | None,
    ) -> dict[str, Any]:
        if self._sampler is not None:
            payload, _response = await self._sampler.generate_json(
                request,
                root_uid=root_uid,
                node_id=node_id if node_id is not None else "",
                validator=validate_judge_payload,
            )
            return payload
        if self._caller is None:
            raise RuntimeError("LLMJudgeScorer requires a sampler or a caller")
        last_error: Exception | None = None
        for _attempt in range(_JUDGE_CALL_ATTEMPTS):
            response = await self._caller(request)
            try:
                payload = parse_json_object(response.text)
                validate_judge_payload(payload)
                return payload
            except ValueError as exc:
                last_error = exc
        raise ValueError(f"invalid judge response: {last_error}")
