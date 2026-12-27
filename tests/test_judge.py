"""LLM judge: prompt registry, judge messages, LLMJudgeScorer caching and validation."""
from __future__ import annotations

import asyncio

import pytest

from mas_labeling.config import LabelingConfig, config_to_dict
from mas_labeling.judge import (
    JUDGE_PROMPT_VERSION,
    JUDGE_SCORER_VERSION,
    LLMJudgeScorer,
    validate_judge_payload,
)
from mas_labeling.llm import LLMRequest, LLMResponse, MockLLM
from mas_labeling.roles import PromptRegistry, judge_messages
from mas_labeling.scorer import GoldRecord
from support import make_config


class _RecordingCaller:
    """Async caller that records requests and replays an exact-match verdict."""

    def __init__(self, gold_answers: set[str] | None = None):
        self.gold_answers = set(gold_answers or set())
        self.requests: list[LLMRequest] = []

    async def __call__(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        answer = str(request.metadata.get("answer", ""))
        correct = answer in self.gold_answers
        import json

        text = json.dumps({"correct": correct}, ensure_ascii=False)
        return LLMResponse(
            text=text,
            prompt_tokens=1,
            completion_tokens=1,
            model=request.model,
            provider="mock",
        )


def test_prompt_registry_includes_judge():
    registry = PromptRegistry.load_default()
    versions = registry.versions()
    assert set(versions) == {"orchestrator", "subagent", "solver", "judge"}
    assert versions["judge"]["version"] == "judge_v1"
    assert len(versions["judge"]["sha256"]) == 64


def test_judge_messages_leak_gold_only_into_judge_messages():
    registry = PromptRegistry.load_default()
    messages = judge_messages(
        query="Which city?",
        answer="Paris",
        gold_answers=["Paris", "City of Light"],
        prompts=registry,
    )
    assert [m["role"] for m in messages] == ["system", "user"]
    content = messages[1]["content"]
    assert "Which city?" in content
    assert "Paris" in content
    assert "City of Light" in content
    assert "{{" not in content


def test_validate_judge_payload_requires_exactly_a_boolean_correct():
    validate_judge_payload({"correct": True})
    validate_judge_payload({"correct": False})
    for bad in ({}, {"correct": "yes"}, {"correct": 1}, {"correct": True, "x": 1}):
        with pytest.raises(ValueError):
            validate_judge_payload(bad)


def test_llm_judge_scorer_exact_match_and_cache():
    gold = {"r1": GoldRecord("r1", ("Paris", "City of Light"))}
    caller = _RecordingCaller(gold_answers={"Paris", "City of Light"})
    scorer = LLMJudgeScorer(
        gold=gold,
        query_by_root={"r1": "Which city?"},
        caller=caller,
    )
    import asyncio

    async def go():
        res = await scorer.score_async("r1", "Paris")
        assert res.score == 1
        assert res.matched is True
        assert res.answer_missing is False
        assert res.scorer_version == JUDGE_SCORER_VERSION
        # Cached: same (root, answer) must not trigger another judge call.
        res2 = await scorer.score_async("r1", "Paris")
        assert res2.score == 1
        # A different answer is a different cache key and triggers a call.
        res3 = await scorer.score_async("r1", "Lyon")
        assert res3.score == 0
        assert res3.matched is False
        # Missing answer: no judge call, answer_missing=True.
        res4 = await scorer.score_async("r1", None)
        assert res4.score == 0
        assert res4.answer_missing is True
        # Wrong root.
        with pytest.raises(KeyError):
            await scorer.score_async("missing", "x")

    asyncio.run(go())
    assert len(caller.requests) == 2  # Paris + Lyon
    req = caller.requests[0]
    assert req.role == "judge"
    assert req.model == "mock-70b"
    assert req.temperature == 0.0
    assert req.max_tokens == 64
    assert req.prompt_version == JUDGE_PROMPT_VERSION
    assert req.metadata == {"root_uid": "r1", "answer": "Paris"}
    joined = "\n".join(m["content"] for m in req.messages)
    assert "Paris" in joined and "City of Light" in joined


def test_mock_llm_judge_role_is_exact_match_equivalent():
    mock = MockLLM(gold_by_root_uid={"r1": ["Paris"]})
    import asyncio

    request = LLMRequest(
        role="judge",
        messages=[],
        model="mock-70b",
        temperature=0.0,
        max_tokens=64,
        metadata={"root_uid": "r1", "answer": "paris"},
    )

    async def go():
        response = await mock.generate(request)
        import json

        payload = json.loads(response.text)
        assert payload == {"correct": True}

    asyncio.run(go())


def test_judge_prompt_version_constant():
    assert JUDGE_PROMPT_VERSION == "judge_v1"


def test_judge_settings_from_config_explicit_and_defaults():
    gold = {"r1": GoldRecord("r1", ("Paris",))}
    query_by_root = {"r1": "Which city?"}

    # No explicit judge block: reuse the orchestrator model when configured,
    # but keep deterministic judge decoding defaults (64 tokens, temp 0).
    raw = config_to_dict(make_config(5))
    raw["models"]["orchestrator"] = {
        "provider": "mock",
        "model": "orch-model",
        "max_tokens": 512,
        "temperature": 0.3,
    }
    cfg = LabelingConfig.model_validate(raw)
    caller = _RecordingCaller({"Paris"})
    scorer = LLMJudgeScorer(
        gold=gold, query_by_root=query_by_root, caller=caller, config=cfg
    )
    asyncio.run(scorer.score_async("r1", "Paris"))
    req = caller.requests[0]
    assert req.model == "orch-model"
    assert req.max_tokens == 64 and req.temperature == 0.0

    # Explicit judge block: model/decoding come from it and enter the cache key.
    raw = config_to_dict(make_config(5))
    raw["models"]["judge"] = {
        "provider": "mock",
        "model": "judge-x",
        "max_tokens": 128,
        "temperature": 0.2,
    }
    cfg = LabelingConfig.model_validate(raw)
    assert cfg.model_for("judge").model == "judge-x"
    assert cfg.temperature_for("judge") == pytest.approx(0.2)
    caller2 = _RecordingCaller({"Paris"})
    scorer2 = LLMJudgeScorer(
        gold=gold, query_by_root=query_by_root, caller=caller2, config=cfg
    )
    res = asyncio.run(scorer2.score_async("r1", "Paris"))
    assert res.score == 1
    req2 = caller2.requests[0]
    assert req2.model == "judge-x"
    assert req2.max_tokens == 128 and req2.temperature == pytest.approx(0.2)
    key = next(iter(scorer2._verdicts))
    assert key[0] == "r1" and key[2] == "Paris"
    assert key[3] == "judge-x"
    assert key[4] == pytest.approx(0.2)
    assert key[5] == 128
    assert key[6] == JUDGE_PROMPT_VERSION
    # Same answer is served from the in-memory verdict cache (no second call).
    again = asyncio.run(scorer2.score_async("r1", "Paris"))
    assert again.score == 1 and len(caller2.requests) == 1

    # Partial explicit judge block inherits provider/model from default while
    # keeping the judge-specific defaults unless overridden.
    raw = config_to_dict(make_config(5))
    raw["models"]["judge"] = {"model": "judge-y"}
    cfg = LabelingConfig.model_validate(raw)
    judge_cfg = cfg.model_for("judge")
    assert judge_cfg.model == "judge-y"
    assert judge_cfg.provider == "mock"
    assert judge_cfg.max_tokens == 64
    assert judge_cfg.temperature == 0.0
