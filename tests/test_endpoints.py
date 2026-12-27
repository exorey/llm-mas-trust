"""Endpoint registry resolution, pooled routing/failover, and preflight probes."""
from __future__ import annotations

import asyncio
import json

import pytest
import yaml

from mas_labeling import cli
from mas_labeling.config import LabelingConfig, config_to_dict, load_config
from mas_labeling.llm import (
    LLMRequest,
    build_client,
    check_config_endpoints,
    probe_endpoint,
    resolve_model_endpoints,
)
from mas_labeling.sampler import ClientPool
from support import MockOpenAIServer, make_config, mock_openai_server


def _openai_raw(monkeypatch, *, models=None, llm=None):
    monkeypatch.setenv("MAS_TEST_KEY", "sk-test")
    raw = config_to_dict(make_config(5))
    raw["models"] = {
        "default": {
            "provider": "openai",
            "model": "test-model",
            "api_key_env": "MAS_TEST_KEY",
            "max_retries": 2,
            "timeout": 10.0,
        }
    }
    if models:
        for role, value in models.items():
            raw["models"][role] = value
    raw["llm"].update(
        {
            "backoff_base_seconds": 0.01,
            "backoff_max_seconds": 0.02,
        }
    )
    if llm:
        raw["llm"].update(llm)
    return raw


def _request(role: str = "solver", **overrides) -> LLMRequest:
    values = {
        "role": role,
        "messages": [{"role": "user", "content": "hello"}],
        "model": "test-model",
        "temperature": 0.0,
        "max_tokens": 16,
        "sample_slot": role,
        "sample_idx": 0,
        "prompt_version": "p1",
        "prompt_sha256": "sha",
        "state_hash": "state",
    }
    values.update(overrides)
    return LLMRequest(**values)


# ------------------------------------------------------- endpoint resolution


def test_endpoint_resolution_precedence_and_pool_settings(monkeypatch):
    raw = _openai_raw(monkeypatch)
    raw["models"]["default"].update(
        {
            "endpoint": "pool",
            "base_urls": ["http://ignored:1/v1"],
            "max_tokens": 16,
        }
    )
    raw["llm"].update(
        {
            "endpoints": {
                "pool": {
                    "base_urls": "http://127.0.0.1:8000/v1, http://127.0.0.1:8001/v1 http://127.0.0.1:8000/v1/",
                    "max_concurrency": 7,
                },
                "other": {"base_urls": ["http://other:9/v1"], "max_concurrency": 3},
            },
            "default_endpoint": "other",
        }
    )
    cfg = LabelingConfig.model_validate(raw)
    endpoints = resolve_model_endpoints(cfg.model_for("solver"), cfg.llm)
    assert [ep.base_url for ep in endpoints] == [
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:8001/v1",
    ]
    assert all(ep.api_key == "sk-test" for ep in endpoints)
    assert all(ep.max_concurrency == 7 for ep in endpoints)
    assert all(ep.name == "pool" for ep in endpoints)

    # base_urls (role-config level) takes precedence over llm.default_endpoint,
    # and base_url takes precedence over llm.default_endpoint as well.
    raw = _openai_raw(monkeypatch)
    raw["models"]["default"]["base_urls"] = ["http://a:1/v1", "http://a:1/v1/"]
    raw["llm"].update(
        {
            "endpoints": {"other": {"base_urls": ["http://other:9/v1"]}},
            "default_endpoint": "other",
        }
    )
    cfg = LabelingConfig.model_validate(raw)
    endpoints = resolve_model_endpoints(cfg.model_for("solver"), cfg.llm)
    assert [ep.base_url for ep in endpoints] == ["http://a:1/v1"]
    assert endpoints[0].max_concurrency == cfg.llm.max_concurrency

    raw = _openai_raw(monkeypatch)
    raw["models"]["default"]["base_url"] = "http://legacy:8000/v1"
    raw["llm"].update(
        {
            "endpoints": {"other": {"base_urls": ["http://other:9/v1"]}},
            "default_endpoint": "other",
        }
    )
    cfg = LabelingConfig.model_validate(raw)
    endpoints = resolve_model_endpoints(cfg.model_for("solver"), cfg.llm)
    assert [ep.base_url for ep in endpoints] == ["http://legacy:8000/v1"]

    # Only default_endpoint set -> use the registry entry.
    raw = _openai_raw(monkeypatch)
    raw["llm"].update(
        {
            "endpoints": {"other": {"base_urls": ["http://other:9/v1"]}},
            "default_endpoint": "other",
        }
    )
    cfg = LabelingConfig.model_validate(raw)
    endpoints = resolve_model_endpoints(cfg.model_for("solver"), cfg.llm)
    assert [ep.base_url for ep in endpoints] == ["http://other:9/v1"]


def test_endpoint_resolution_keys_and_errors(monkeypatch):
    monkeypatch.delenv("MAS_TEST_KEY", raising=False)
    # Local URL without a key falls back to the vLLM dummy key.
    raw = _openai_raw(monkeypatch)
    monkeypatch.delenv("MAS_TEST_KEY", raising=False)
    raw["llm"].update(
        {
            "endpoints": {"local": {"base_urls": ["http://127.0.0.1:8000/v1"]}},
            "default_endpoint": "local",
        }
    )
    cfg = LabelingConfig.model_validate(raw)
    endpoints = resolve_model_endpoints(cfg.model_for("solver"), cfg.llm)
    assert endpoints[0].api_key == "EMPTY"

    # Explicit api_key overrides env lookup.
    endpoints = resolve_model_endpoints(
        cfg.model_for("solver"), cfg.llm, api_key="sk-explicit"
    )
    assert endpoints[0].api_key == "sk-explicit"

    # Remote URL without a key is an explicit error naming the env var.
    raw = _openai_raw(monkeypatch)
    monkeypatch.delenv("MAS_TEST_KEY", raising=False)
    raw["llm"].update(
        {
            "endpoints": {"remote": {"base_urls": ["https://api.example.com/v1"]}},
            "default_endpoint": "remote",
        }
    )
    cfg = LabelingConfig.model_validate(raw)
    with pytest.raises(RuntimeError, match="missing API key: export MAS_TEST_KEY"):
        resolve_model_endpoints(cfg.model_for("solver"), cfg.llm)

    # No base URL at all is a clear ValueError (not an auth error).
    raw = _openai_raw(monkeypatch)
    monkeypatch.setenv("MAS_TEST_KEY", "sk-test")
    cfg = LabelingConfig.model_validate(raw)
    with pytest.raises(ValueError, match="has no base URL"):
        resolve_model_endpoints(cfg.model_for("solver"), cfg.llm)


# ----------------------------------------------------------- pooled client


def test_pooled_client_round_robin_and_failover(monkeypatch):
    with MockOpenAIServer(model="test-model") as s1, MockOpenAIServer(model="test-model") as s2:
        raw = _openai_raw(
            monkeypatch,
            llm={
                "endpoints": {
                    "pool": {
                        "base_urls": [s1.base_url, s2.base_url],
                        "max_concurrency": 4,
                        "api_key_env": "MAS_TEST_KEY",
                    }
                },
                "default_endpoint": "pool",
            },
        )
        cfg = LabelingConfig.model_validate(raw)

        async def scenario():
            client = build_client(cfg.model_for("solver"), cfg.llm)
            try:
                r1 = await client.generate(_request())
                r2 = await client.generate(_request())
                return r1, r2, client.endpoint_stats
            finally:
                await client.close()

        r1, r2, stats = asyncio.run(scenario())
        assert r1.text == '{"answer":"ok"}' and r1.attempts == 1
        assert len(s1.chat_requests) == 1 and len(s2.chat_requests) == 1
        assert s1.chat_requests[0]["authorization"] == "Bearer sk-test"
        assert s1.chat_requests[0]["body"]["model"] == "test-model"
        assert s1.chat_requests[0]["body"]["max_tokens"] == 16
        assert [st["requests"] for st in stats] == [1, 1]

    # First replica fails transiently once; the wrapper fails over to the
    # second replica and never touches the cache key / request identity.
    with MockOpenAIServer(model="test-model", fail_first=1) as bad, MockOpenAIServer(
        model="test-model"
    ) as good:
        raw = _openai_raw(
            monkeypatch,
            llm={
                "endpoints": {
                    "pool": {"base_urls": [bad.base_url, good.base_url], "max_concurrency": 4}
                },
                "default_endpoint": "pool",
            },
        )
        cfg = LabelingConfig.model_validate(raw)

        async def failover():
            client = build_client(cfg.model_for("solver"), cfg.llm)
            try:
                first = await client.generate(_request())
                second = await client.generate(_request())
                return first, second, client.endpoint_stats
            finally:
                await client.close()

        first, second, stats = asyncio.run(failover())
        assert first.text == second.text == '{"answer":"ok"}'
        assert first.attempts == 2 and second.attempts == 1
        assert bad.failed == 1
        assert len(bad.chat_requests) == 2 and len(good.chat_requests) == 1
        assert [st["requests"] for st in stats] == [2, 1]
        assert [st["failures"] for st in stats] == [1, 0]


def test_pooled_concurrency_is_shared_across_roles(monkeypatch):
    with MockOpenAIServer(model="test-model", delay=0.05) as s1, MockOpenAIServer(
        model="test-model", delay=0.05
    ) as s2:
        raw = _openai_raw(
            monkeypatch,
            llm={
                "endpoints": {
                    "pool": {
                        "base_urls": [s1.base_url, s2.base_url],
                        "max_concurrency": 1,
                    }
                },
                "default_endpoint": "pool",
            },
        )
        cfg = LabelingConfig.model_validate(raw)

        async def scenario():
            pool = ClientPool(cfg)
            try:
                roles = ["solver", "orchestrator", "subagent", "judge"]
                responses = await asyncio.gather(
                    *(pool.generate(role, _request(role=role)) for role in roles)
                )
                stats = pool._clients["solver"].endpoint_stats
                # All roles shared a single EndpointPool (one per endpoint tuple).
                pool_ids = {id(pool._clients[role]._pool) for role in ClientPool.ROLES}
                return responses, stats, pool_ids
            finally:
                await pool.close()

        responses, stats, pool_ids = asyncio.run(scenario())
        assert all(resp.text == '{"answer":"ok"}' for resp in responses)
        assert len(s1.chat_requests) + len(s2.chat_requests) == 4
        assert s1.max_active <= 1 and s2.max_active <= 1
        assert sum(st["requests"] for st in stats) == 4
        assert len(pool_ids) == 1


# ------------------------------------------------------------- preflight


def test_probe_endpoint_and_check_config_endpoints(monkeypatch):
    with mock_openai_server(model="test-model") as s1, mock_openai_server(
        model="org/test-model"
    ) as s2:
        raw = _openai_raw(
            monkeypatch,
            llm={
                "endpoints": {
                    "pool": {
                        "base_urls": [s1.base_url, s2.base_url],
                        "max_concurrency": 4,
                        "api_key_env": "MAS_TEST_KEY",
                    }
                },
                "default_endpoint": "pool",
            },
        )
        cfg = LabelingConfig.model_validate(raw)

        probed = probe_endpoint(s1.base_url, "sk-test")
        assert probed["ok"] is True and probed["status_code"] == 200
        assert probed["served_models"] == ["test-model"]
        assert probed["latency_ms"] is not None and probed["latency_ms"] >= 0.0

        result = check_config_endpoints(cfg)
        assert result["ok"] is True
        assert result["default_model"] == "test-model"
        assert result["errors"] == []
        assert sorted(row["base_url"] for row in result["endpoints"]) == sorted(
            [s1.base_url, s2.base_url]
        )
        for row in result["endpoints"]:
            assert row["ok"] is True and row["model_match"] is True
            assert row["checked_models"] == ["test-model"]
            assert row["roles"] == [
                "judge",
                "orchestrator",
                "screening",
                "solver",
                "subagent",
            ]
            assert row["expected_models"] == ["test-model"]
        assert set(result["roles"]) == {
            "orchestrator",
            "subagent",
            "solver",
            "screening",
            "judge",
        }
        assert result["roles"]["solver"]["endpoints"] == [s1.base_url, s2.base_url]
        assert s1.models_requests >= 1 and s2.models_requests >= 1

    # Served model name mismatch fails preflight.
    with mock_openai_server(model="different-model") as wrong:
        raw = _openai_raw(
            monkeypatch,
            llm={
                "endpoints": {"pool": {"base_urls": [wrong.base_url]}},
                "default_endpoint": "pool",
            },
        )
        cfg = LabelingConfig.model_validate(raw)
        result = check_config_endpoints(cfg)
        assert result["ok"] is False
        row = result["endpoints"][0]
        assert row["ok"] is True and row["model_match"] is False
        assert row["served_models"] == ["different-model"]
        assert row["checked_models"] == ["test-model"]

    # Unhealthy /models endpoint reports status and error.
    with mock_openai_server(model="test-model", models_status=503) as down:
        result = probe_endpoint(down.base_url, "k", timeout=2.0)
        assert result["ok"] is False and result["status_code"] == 503
        assert "HTTP 503" in result["error"]
        raw = _openai_raw(
            monkeypatch,
            llm={
                "endpoints": {"pool": {"base_urls": [down.base_url]}},
                "default_endpoint": "pool",
            },
        )
        cfg = LabelingConfig.model_validate(raw)
        failed = check_config_endpoints(cfg)
        assert failed["ok"] is False
        assert failed["endpoints"][0]["ok"] is False

    # Mock-only configs are trivially OK and perform no network probes.
    mock_cfg = make_config(5)
    mock_result = check_config_endpoints(mock_cfg)
    assert mock_result["ok"] is True and mock_result["endpoints"] == []
    assert mock_result["roles"]["solver"] == {"provider": "mock", "model": "mock-70b"}

    # Role-specific models are checked with their own model name when the
    # default model is not routed to that endpoint.
    with mock_openai_server(model="test-model") as s_main, mock_openai_server(
        model="wrong-screen"
    ) as s_screen:
        raw = _openai_raw(
            monkeypatch,
            models={
                "screening": {
                    "provider": "openai",
                    "model": "screen-model",
                    "base_urls": [s_screen.base_url],
                }
            },
            llm={
                "endpoints": {"pool": {"base_urls": [s_main.base_url]}},
                "default_endpoint": "pool",
            },
        )
        cfg = LabelingConfig.model_validate(raw)
        assert cfg.models.screening.model == "screen-model"
        role_result = check_config_endpoints(cfg)
        assert role_result["ok"] is False
        by_url = {row["base_url"]: row for row in role_result["endpoints"]}
        main_row = by_url[s_main.base_url]
        assert main_row["ok"] is True and main_row["model_match"] is True
        assert main_row["checked_models"] == ["test-model"]
        screen_row = by_url[s_screen.base_url]
        assert screen_row["ok"] is True and screen_row["model_match"] is False
        assert screen_row["checked_models"] == ["screen-model"]
        assert screen_row["expected_models"] == ["screen-model"]
        assert screen_row["roles"] == ["screening"]


def test_check_endpoints_checks_active_role_models_and_cascade_screening(monkeypatch):
    llm = {}
    with mock_openai_server(model="test-model") as server:
        llm = {
            "endpoints": {"pool": {"base_urls": [server.base_url]}},
            "default_endpoint": "pool",
        }
        # cascade off: the unused screening placeholder shares the endpoint
        # with active core roles and must not fail preflight.
        raw = _openai_raw(
            monkeypatch,
            models={"screening": {"provider": "openai", "model": "screen-model"}},
            llm=llm,
        )
        cfg = LabelingConfig.model_validate(raw)
        res = check_config_endpoints(cfg)
        assert res["ok"] is True
        row = res["endpoints"][0]
        assert row["checked_models"] == ["test-model"]
        assert row["expected_models"] == ["screen-model", "test-model"]
        assert row["roles"] == [
            "judge",
            "orchestrator",
            "screening",
            "solver",
            "subagent",
        ]

        # cascade screen: the screening model is active and must be served too.
        raw_screen = _openai_raw(
            monkeypatch,
            models={"screening": {"provider": "openai", "model": "screen-model"}},
            llm=llm,
        )
        raw_screen["cascade"]["mode"] = "screen"
        cfg_screen = LabelingConfig.model_validate(raw_screen)
        res_screen = check_config_endpoints(cfg_screen)
        assert res_screen["ok"] is False
        row_screen = res_screen["endpoints"][0]
        assert row_screen["ok"] is True and row_screen["model_match"] is False
        assert row_screen["checked_models"] == ["screen-model", "test-model"]

        # Active role-specific models are checked even on a shared endpoint.
        raw_orch = _openai_raw(
            monkeypatch,
            models={"orchestrator": {"provider": "openai", "model": "orch-model"}},
            llm=llm,
        )
        cfg_orch = LabelingConfig.model_validate(raw_orch)
        res_orch = check_config_endpoints(cfg_orch)
        assert res_orch["ok"] is False
        assert res_orch["endpoints"][0]["checked_models"] == [
            "orch-model",
            "test-model",
        ]

        # When screening uses the served model too, cascade preflight passes.
        raw_same = _openai_raw(monkeypatch, models={"screening": {"provider": "openai"}}, llm=llm)
        raw_same["cascade"]["mode"] = "screen"
        cfg_same = LabelingConfig.model_validate(raw_same)
        res_same = check_config_endpoints(cfg_same)
        assert res_same["ok"] is True
        assert res_same["endpoints"][0]["checked_models"] == ["test-model"]


def test_cli_check_endpoints_json_and_deploy_overlay(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MAS_TEST_KEY", "sk-test")
    with mock_openai_server(model="test-model") as server:
        base = tmp_path / "base.yaml"
        base_raw = _openai_raw(
            monkeypatch,
            llm={
                "endpoints": {"local": {"base_urls": "http://127.0.0.1:9/v1"}},
                "default_endpoint": "local",
            },
        )
        base.write_text(yaml.safe_dump(base_raw, sort_keys=False), encoding="utf-8")
        deploy = tmp_path / "deploy.yaml"
        deploy.write_text(
            yaml.safe_dump(
                {"llm": {"endpoints": {"local": {"base_urls": [server.base_url]}}}},
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        # Without the deploy overlay the dead port fails.
        assert (
            cli.main(
                [
                    "check-endpoints",
                    "--config",
                    str(base),
                    "--timeout",
                    "1",
                    "--json",
                ]
            )
            == 1
        )
        failed = json.loads(capsys.readouterr().out)
        assert failed["ok"] is False

        # With the overlay merged, the mock replica passes and exits 0.
        assert (
            cli.main(
                [
                    "check-endpoints",
                    "--config",
                    str(base),
                    "--deploy",
                    str(deploy),
                    "--json",
                ]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True
        assert payload["endpoints"][0]["base_url"] == server.base_url
        assert payload["endpoints"][0]["model_match"] is True

        # Human-readable mode also exits 0 and mentions the endpoint.
        assert (
            cli.main(
                [
                    "check-endpoints",
                    "--config",
                    str(base),
                    "--deploy",
                    str(deploy),
                ]
            )
            == 0
        )
        text = capsys.readouterr().out
        assert "OK" in text and "ok: True" in text


def test_load_config_with_deploy_overlay_merges_and_expands_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MAS_TEST_KEY", "sk-test")
    monkeypatch.setenv("MAS_DEPLOY_URLS", "http://127.0.0.1:9100/v1,http://127.0.0.1:9101/v1")
    base = tmp_path / "base.yaml"
    base.write_text(
        yaml.safe_dump(
            _openai_raw(monkeypatch, llm={"default_endpoint": "local"}),
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    # The base config declares no llm.endpoints yet; the overlay supplies the
    # registry and default endpoint, so load_config must validate after merge.
    raw_base = yaml.safe_load(base.read_text(encoding="utf-8"))
    raw_base["llm"].pop("default_endpoint", None)
    base.write_text(yaml.safe_dump(raw_base, sort_keys=False), encoding="utf-8")

    deploy = tmp_path / "deploy.yaml"
    deploy.write_text(
        yaml.safe_dump(
            {
                "run": {"workers": 12},
                "llm": {
                    "endpoints": {
                        "local": {
                            "base_urls": "${MAS_DEPLOY_URLS}",
                            "max_concurrency": 5,
                        }
                    },
                    "default_endpoint": "local",
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    cfg = load_config(base, deploy=deploy)
    assert cfg.run.workers == 12
    assert cfg.llm.default_endpoint == "local"
    assert cfg.llm.endpoints["local"].base_urls == [
        "http://127.0.0.1:9100/v1",
        "http://127.0.0.1:9101/v1",
    ]
    assert cfg.llm.endpoints["local"].max_concurrency == 5
    endpoints = resolve_model_endpoints(cfg.model_for("solver"), cfg.llm)
    assert [ep.base_url for ep in endpoints] == [
        "http://127.0.0.1:9100/v1",
        "http://127.0.0.1:9101/v1",
    ]
    assert all(ep.max_concurrency == 5 for ep in endpoints)

    # A deploy file whose root is not a mapping is rejected clearly.
    bad = tmp_path / "bad_deploy.yaml"
    bad.write_text("- item\n", encoding="utf-8")
    with pytest.raises(ValueError, match="deploy config root must be a mapping"):
        load_config(base, deploy=bad)
