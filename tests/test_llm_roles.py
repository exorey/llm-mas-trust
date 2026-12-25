"""LLM request identity (cache key), mock, sampler cache/budget/format retries, role prompts."""
from __future__ import annotations

import asyncio
import dataclasses
import sqlite3

import pytest

from mas_labeling.config import LLMConfig, ModelConfig, ToolsConfig
from mas_labeling.llm import (
    AsyncRateLimiter,
    LLMRequest,
    LLMResponse,
    MockLLM,
    OpenAICompatibleClient,
    build_client,
)
from mas_labeling.roles import (
    PromptRegistry,
    action_text,
    orchestrator_messages,
    solver_messages,
    subagent_initial_messages,
    subagent_observation_message,
)
from mas_labeling.sampler import BudgetExhausted, FormatError, Sampler
from mas_labeling.state import AgentState, Turn
from mas_labeling.storage import Storage
from mas_labeling.utils import parse_json_object

from support import make_config


def _request(**overrides) -> LLMRequest:
    base = dict(
        role="solver",
        messages=[{"role": "user", "content": "Solve: what is 2+2?"}],
        model="mock-70b",
        temperature=0.7,
        max_tokens=64,
        seed=123,
        sample_slot="solver",
        sample_idx=0,
        prompt_version="solver_v1",
        prompt_sha256="abc123",
        state_hash="state-hash-1",
        metadata={"query": "what is 2+2?", "turn_count": 0},
    )
    base.update(overrides)
    return LLMRequest(**base)


# --------------------------------------------------------------- cache key


@pytest.mark.parametrize(
    "field,value",
    [
        ("state_hash", "state-hash-2"),
        ("sample_idx", 1),
        ("model", "other-model"),
        ("temperature", 0.0),
        ("seed", 999),
        ("seed", None),
        ("prompt_version", "solver_v2"),
        ("prompt_sha256", "def456"),
        ("sample_slot", "solver:fmt1"),
        ("max_tokens", 128),
        ("role", "screening"),
        ("messages", [{"role": "user", "content": "different"}]),
    ],
)
def test_request_hash_changes_with_every_cache_identity_component(field, value):
    base = _request()
    mutated = dataclasses.replace(base, **{field: value})
    assert mutated.request_hash() != base.request_hash(), field


def test_request_hash_ignores_metadata_and_is_stable_across_instances():
    base = _request()
    other = _request(
        metadata={"query": "different metadata", "turn_count": 5, "candidate_idx": 3}
    )
    # Diagnostics metadata is never part of the cache key (the mock oracle must
    # not leak into cache identity).
    assert other.request_hash() == base.request_hash()
    assert other.cache_material() == base.cache_material()
    assert _request().request_hash() == base.request_hash()
    material = base.cache_material()
    for key in (
        "state_hash",
        "sample_idx",
        "model",
        "temperature",
        "seed",
        "prompt_version",
        "sample_slot",
        "prompt_sha256",
        "messages",
    ):
        assert key in material


# --------------------------------------------------------------------- mock


def test_mock_llm_deterministic_solver_oracle_and_roles():
    mock = MockLLM(gold_by_query={"q?": "GOLD-X"}, record_calls=True)
    req_correct = _request(metadata={"query": "q?", "turn_count": 1}, sample_idx=4)
    req_wrong = _request(metadata={"query": "q?", "turn_count": 1}, sample_idx=8)
    first = asyncio.run(mock.generate(req_correct))
    second = asyncio.run(mock.generate(req_correct))
    wrong = asyncio.run(mock.generate(req_wrong))
    assert parse_json_object(first.text) == {"answer": "GOLD-X"}
    assert first.text == second.text
    assert parse_json_object(wrong.text) == {"answer": "INCORRECT"}
    assert first.prompt_tokens > 0 and first.completion_tokens > 0
    assert mock.total_calls == 3
    assert mock.call_counts["solver"] == 3
    # Turn schedule (5, 7, 8, 9, 10) controls passes.
    mock2 = MockLLM(gold_by_query={"q?": "G"}, correct_by_turn=(0, 1), screening_correct_by_turn=(2,))
    t0 = asyncio.run(mock2.generate(_request(metadata={"query": "q?", "turn_count": 0}, sample_idx=0)))
    assert parse_json_object(t0.text)["answer"] == "INCORRECT"
    t1 = asyncio.run(mock2.generate(_request(metadata={"query": "q?", "turn_count": 1}, sample_idx=0)))
    assert parse_json_object(t1.text)["answer"] == "G"
    scr = asyncio.run(
        mock2.generate(_request(role="screening", metadata={"query": "q?", "turn_count": 0}, sample_idx=1))
    )
    assert parse_json_object(scr.text)["answer"] == "G"

    orch_req = _request(
        role="orchestrator",
        metadata={"state_hash": "s1", "candidate_idx": 0},
        messages=[{"role": "user", "content": "ask"}],
    )
    orch = parse_json_object(asyncio.run(mock.generate(orch_req)).text)
    assert set(orch) == {"question"} and orch["question"]
    sub_req = _request(
        role="subagent",
        metadata={"state_hash": "s1", "candidate_idx": 0, "question": orch["question"], "tool_step": 0},
        messages=[{"role": "user", "content": "sub"}],
    )
    sub = parse_json_object(asyncio.run(mock.generate(sub_req)).text)
    assert sub == {"action": "answer", "answer": sub["answer"]}
    assert sub["answer"].startswith("Verified dossier")
    # Unknown role is an error; a mock run never fabricates a response.
    with pytest.raises(ValueError, match="does not know role"):
        asyncio.run(mock.generate(_request(role="bogus")))


# ------------------------------------------------------------------ sampler


class _CountingPool:
    """Minimal pool double recording calls and returning queued responses."""

    def __init__(self, texts: list[str]):
        self.texts = list(texts)
        self.calls: list[LLMRequest] = []

    async def generate(self, role: str, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        text = self.texts.pop(0) if self.texts else "{}"
        return LLMResponse(
            text=text,
            prompt_tokens=100,
            completion_tokens=20,
            model=request.model,
            provider="test",
            latency_ms=1.0,
        )

    async def close(self) -> None:
        return None


def _storage(tmp_path) -> Storage:
    return Storage(tmp_path / "sampler.sqlite3")


def test_sampler_cache_hit_live_call_and_cost_ledger(tmp_path):
    config = make_config(
        5,
        models={
            "default": {
                "provider": "mock",
                "model": "mock-70b",
                "input_usd_per_mtok": 10.0,
                "output_usd_per_mtok": 20.0,
            }
        },
        run={"max_labeling_tokens": 100_000, "max_labeling_usd": 100.0},
        llm={"role_concurrency": {"solver": 4, "orchestrator": 4, "subagent": 4}},
    )
    storage = _storage(tmp_path)
    try:
        pool = _CountingPool(['{"answer":"ok"}', '{"answer":"never-used"}'])
        sampler = Sampler(config, storage, pool)
        req = _request()

        async def go():
            first, cached1 = await sampler.generate(req, root_uid="r1", node_id="n1")
            second, cached2 = await sampler.generate(req, root_uid="r1", node_id="n1")
            return first, cached1, second, cached2

        first, cached1, second, cached2 = asyncio.run(go())
        assert cached1 is False and cached2 is True
        assert first.text == second.text == '{"answer":"ok"}'
        assert second.request_id == "cache-hit" and second.attempts == 0
        assert len(pool.calls) == 1
        assert sampler.live_calls == 1 and sampler.cache_hits == 1
        assert sampler.node_counters("r1", "n1") == {"live_calls": 1, "cache_hits": 1}
        assert sampler.node_counters("r1", "n2") == {"live_calls": 0, "cache_hits": 0}

        conn = sqlite3.connect(tmp_path / "sampler.sqlite3")
        try:
            calls = conn.execute("SELECT role, prompt_tokens, completion_tokens, cost_usd FROM model_calls").fetchall()
            spent = dict(conn.execute("SELECT kind, spent FROM run_ledger").fetchall())
            reserved = dict(conn.execute("SELECT kind, reserved FROM run_ledger").fetchall())
            cache_count = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
            statuses = [r[0] for r in conn.execute("SELECT status FROM cost_reservations").fetchall()]
        finally:
            conn.close()
        assert calls == [("solver", 100, 20, pytest.approx(100 / 1e6 * 10.0 + 20 / 1e6 * 20.0))]
        # 120 tokens total and $0.0014 total spent; pending reservation is zero.
        assert spent["tokens"] == pytest.approx(120.0)
        assert spent["usd"] == pytest.approx(0.0014)
        assert reserved["tokens"] == pytest.approx(0.0) and reserved["usd"] == pytest.approx(0.0)
        assert cache_count == 1
        assert statuses == ["settled"]
        # A cached call created no extra model call or reservation.
        assert len(statuses) == 1
    finally:
        storage.close()


def test_sampler_budget_exhausted_releases_reservation_and_skips_model(tmp_path):
    config = make_config(
        5,
        models={
            "default": {
                "provider": "mock",
                "model": "mock-70b",
                "input_usd_per_mtok": 1.0,
                "output_usd_per_mtok": 1.0,
            }
        },
        run={"max_labeling_tokens": 5},  # far below any request estimate
    )
    storage = _storage(tmp_path)
    try:
        pool = _CountingPool(['{"answer":"ok"}'])
        sampler = Sampler(config, storage, pool)
        with pytest.raises(BudgetExhausted) as info:
            asyncio.run(sampler.generate(_request(), root_uid="r1", node_id="n1"))
        assert "tokens" in info.value.reason or "budget" in info.value.reason
        assert pool.calls == []
        assert sampler.live_calls == 0
        conn = sqlite3.connect(tmp_path / "sampler.sqlite3")
        try:
            assert conn.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0] == 0
            assert dict(conn.execute("SELECT kind, reserved FROM run_ledger").fetchall()) == {
                "tokens": 0.0,
                "usd": 0.0,
            }
        finally:
            conn.close()
    finally:
        storage.close()


def test_generate_json_retries_with_distinct_cache_slots_and_raises_format_error(tmp_path):
    config = make_config(5, llm={"format_retries": 2})
    storage = _storage(tmp_path)
    try:
        # First two attempts return malformed / schema-invalid JSON; third is valid.
        pool = _CountingPool(["not-json", '{"wrong": 1}', '{"answer":"ok"}'])
        sampler = Sampler(config, storage, pool)

        def validator(obj):
            if "answer" not in obj:
                raise ValueError("missing answer")

        payload, response = asyncio.run(
            sampler.generate_json(_request(), root_uid="r1", node_id="n1", validator=validator)
        )
        assert payload == {"answer": "ok"}
        assert [r.sample_slot for r in pool.calls] == ["solver", "solver:fmt1", "solver:fmt2"]
        assert pool.calls[0].request_hash() != pool.calls[1].request_hash()
        # Three distinct cache entries for the three attempts.
        conn = sqlite3.connect(tmp_path / "sampler.sqlite3")
        try:
            slots = {r[0] for r in conn.execute("SELECT sample_slot FROM llm_cache").fetchall()}
        finally:
            conn.close()
        assert slots == {"solver", "solver:fmt1", "solver:fmt2"}

        # Repeating the same logical request now replays the cached valid attempt
        # only after the first cached invalid attempts fail again -> zero live calls.
        pool2 = _CountingPool([])
        sampler2 = Sampler(config, storage, pool2)
        payload2, _ = asyncio.run(
            sampler2.generate_json(_request(), root_uid="r1", node_id="n2", validator=validator)
        )
        assert payload2 == {"answer": "ok"}
        assert pool2.calls == [] and sampler2.live_calls == 0 and sampler2.cache_hits == 3

        # Exhausted retries raise FormatError and record every attempt.
        pool3 = _CountingPool(["bad", "bad2", "bad3"])
        sampler3 = Sampler(config, storage, pool3)
        with pytest.raises(FormatError):
            asyncio.run(
                sampler3.generate_json(
                    _request(state_hash="other-state"),
                    root_uid="r1",
                    node_id="n3",
                    validator=validator,
                )
            )
        assert len(pool3.calls) == 3
    finally:
        storage.close()


def test_sampler_failed_live_call_releases_cost_reservation(tmp_path):
    class FailingPool:
        async def generate(self, role, request):
            raise RuntimeError("upstream exploded")

    config = make_config(
        5,
        models={"default": {"provider": "mock", "model": "m", "input_usd_per_mtok": 5.0}},
        run={"max_labeling_tokens": 100_000, "max_labeling_usd": 100.0},
    )
    storage = _storage(tmp_path)
    try:
        sampler = Sampler(config, storage, FailingPool())
        with pytest.raises(RuntimeError, match="upstream exploded"):
            asyncio.run(sampler.generate(_request(), root_uid="r1", node_id="n1"))
        conn = sqlite3.connect(tmp_path / "sampler.sqlite3")
        try:
            assert dict(conn.execute("SELECT kind, reserved FROM run_ledger").fetchall()) == {
                "tokens": 0.0,
                "usd": 0.0,
            }
            assert [r[0] for r in conn.execute("SELECT status FROM cost_reservations").fetchall()] == ["released"]
            assert conn.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0] == 0
        finally:
            conn.close()
        assert sampler.live_calls == 0
    finally:
        storage.close()


def test_async_rate_limiter_and_client_construction_errors(monkeypatch):
    async def go():
        limiter = AsyncRateLimiter(6000, tokens_per_minute=600_000)
        for _ in range(5):
            await limiter.acquire(100)
        await limiter.refund_tokens(100, 10)

    asyncio.run(go())

    config = LLMConfig()
    mc = ModelConfig(provider="mock", model="m")
    with pytest.raises(ValueError, match="mock provider needs a MockLLM"):
        build_client(mc, config)
    # Missing key for a hosted provider is rejected eagerly.
    monkeypatch.delenv("PYTEST_MISSING_KEY_XYZ", raising=False)
    hosted = ModelConfig(provider="openai", model="gpt", api_key_env="PYTEST_MISSING_KEY_XYZ")
    with pytest.raises(RuntimeError, match="missing API key"):
        OpenAICompatibleClient(hosted, config)
    # Mock provider never requires a key.
    assert build_client(mc, config, mock_llm=MockLLM()) is not None


# ------------------------------------------------------------- role prompts


def test_prompt_registry_versions_and_role_message_contracts():
    registry = PromptRegistry.load_default()
    versions = registry.versions()
    assert set(versions) == {"orchestrator", "subagent", "solver", "judge"}
    for name in ("orchestrator", "subagent", "solver", "judge"):
        assert versions[name]["version"] == f"{name}_v1"
        assert len(versions[name]["sha256"]) == 64
    state = AgentState(query="Who painted the Mona Lisa?", turns=(Turn("Which artist?", "Leonardo da Vinci."),))

    orch = orchestrator_messages(state, 3, registry)
    assert [m["role"] for m in orch] == ["system", "user"]
    assert "Who painted the Mona Lisa?" in orch[1]["content"]
    assert "Leonardo da Vinci." in orch[1]["content"]
    assert "3" in orch[1]["content"]
    assert "{{" not in orch[1]["content"]

    sub = subagent_initial_messages(state, "Find the museum.", registry)
    assert [m["role"] for m in sub] == ["system", "user"]
    assert "Find the museum." in sub[1]["content"]
    assert "search" in sub[1]["content"] and "read" in sub[1]["content"]
    assert "{{" not in sub[1]["content"]

    solver = solver_messages(state, registry)
    assert [m["role"] for m in solver] == ["system", "user"]
    assert "JSON" in solver[0]["content"]
    assert "Who painted the Mona Lisa?" in solver[1]["content"]
    assert "{{" not in solver[1]["content"]

    # Actions/observations are canonical JSON and carry tool results as user turns.
    text = action_text({"action": "search", "query": "x"})
    assert parse_json_object(text) == {"action": "search", "query": "x"}
    obs = subagent_observation_message({"ok": True, "results": []})
    assert obs["role"] == "user"
    assert obs["content"].startswith("TOOL RESULT (JSON):\n")
    assert parse_json_object(obs["content"].split("\n", 1)[1]) == {"ok": True, "results": []}

    # Prompts include the tool protocol instructions needed by the mock tests.
    assert ToolsConfig(kind="none").kind == "none"
    assert dataclasses.is_dataclass(LLMRequest)
