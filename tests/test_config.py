"""Config schema validation, YAML 1.1 `off` handling, and shipped configs."""
from __future__ import annotations

import copy

import pytest
import yaml
from pydantic import ValidationError

from mas_labeling.config import (
    LabelingConfig,
    config_hash,
    config_to_dict,
    load_config,
)

from support import ROOT, make_config, _merge


def test_yaml_1_1_unquoted_off_parses_as_bool_and_is_rejected():
    # PyYAML implements YAML 1.1: bare `off` becomes False, which pydantic's
    # Literal["off", "screen"] rightly rejects.  Configs must quote "off".
    parsed = yaml.safe_load("cascade:\n  mode: off\n")
    assert parsed["cascade"]["mode"] is False
    with pytest.raises(ValidationError):
        LabelingConfig.model_validate(parsed)
    quoted = yaml.safe_load('cascade:\n  mode: "off"\n')
    assert quoted["cascade"]["mode"] == "off"
    cfg = LabelingConfig.model_validate(quoted)
    assert cfg.cascade.mode == "off"


def test_every_shipped_config_loads_and_quotes_cascade_mode():
    config_dir = ROOT / "configs"
    paths = sorted(config_dir.glob("*.yaml"))
    assert len(paths) >= 8
    for path in paths:
        text = path.read_text(encoding="utf-8")
        raw = yaml.safe_load(text)
        # Every labeling config has a cascade block; eval configs may reference mode only in tools.
        if "cascade" in raw:
            assert isinstance(raw["cascade"].get("mode"), str), f"{path.name} must quote cascade.mode"
            assert raw["cascade"]["mode"] in {"off", "screen"}
        if path.name.startswith("eval_"):
            from mas_labeling.eval import load_eval_config

            ec = load_eval_config(path)
            assert ec.n_matrix_configs >= 1
        else:
            cfg = load_config(path)
            assert cfg.run.roots_total >= 1
            assert cfg.projection.m_eff >= 1.0
            assert cfg.sampling.alpha > 0


def test_key_shipped_config_parameters_match_spec():
    strict = load_config(ROOT / "configs" / "browsecomp_strict_a100.yaml")
    assert strict.sampling.K == 10
    assert strict.sampling.tau == 0.7
    assert strict.sampling.N == 8
    assert strict.sampling.M_max == 3
    assert strict.sampling.D_max == 6
    assert strict.sampling.alpha == 0.5
    assert strict.sampling.eps_ig == 0.05
    assert strict.sampling.p_min == 0.6
    assert strict.sampling.p_stop == 0.9
    assert strict.sampling.delta_tie == 0.05
    assert strict.sampling.gate_mode == "strict"
    assert strict.cascade.mode == "off"
    assert strict.run.max_solver_samples is not None
    assert strict.run.require_projection_pass is True

    ref = load_config(ROOT / "configs" / "browsecomp_strict_D5_reference.yaml")
    assert ref.sampling.D_max == 5
    assert ref.sampling.M_max == 3
    assert ref.cascade.mode == "off"

    acc = load_config(ROOT / "configs" / "browsecomp_accuracy_first.yaml")
    assert acc.sampling.gate_mode == "accuracy_first"
    assert acc.sampling.M_max == 2 and acc.sampling.D_max == 5 and acc.sampling.B == 1500
    # Stage: separate run name from the strict run.
    assert acc.run.name != strict.run.name

    screen = load_config(ROOT / "configs" / "browsecomp_screen_cascade.yaml")
    assert screen.cascade.mode == "screen"
    assert 0.0 <= screen.cascade.screen_min_p_pre < 1.0
    assert screen.sampling.gate_mode == "strict"


def test_extra_fields_are_forbidden():
    with pytest.raises(ValidationError):
        LabelingConfig.model_validate({"sampling": {"K": 10, "unknown_knob": 1}})
    with pytest.raises(ValidationError):
        LabelingConfig.model_validate({"run": {"typo_field": True}})
    with pytest.raises(ValidationError):
        LabelingConfig.model_validate({"projection": {"m_eff": 2.0, "extra": 1}})


@pytest.mark.parametrize(
    "sampling, message",
    [
        ({"alpha": 0.0}, "smoothing"),
        ({"alpha": -0.5}, "smoothing"),
        ({"K": 0}, ">= 1"),
        ({"N": 0}, ">= 1"),
        ({"M_max": 0}, ">= 1"),
        ({"D_max": 1}, "D_max"),
        ({"B": -1}, "B must be"),
        ({"eps_ig": -0.01}, "eps_ig"),
        ({"p_min": 0.0}, "inside"),
        ({"p_min": 1.0}, "inside"),
        ({"p_stop": 0.0}, "inside"),
        ({"p_stop": 1.0}, "inside"),
        ({"tau": 0.0}, "tau"),
        ({"tau": 2.5}, "tau"),
        ({"gate_mode": "off"}, "gate_mode"),
    ],
)
def test_invalid_sampling_parameters_rejected(sampling, message):
    raw = config_to_dict(make_config(5))
    raw["sampling"] = _merge(raw["sampling"], sampling)
    with pytest.raises(ValidationError) as exc:
        LabelingConfig.model_validate(raw)
    assert message.lower() in str(exc.value).lower()


def test_depth_schedule_validation():
    base = config_to_dict(make_config(5))
    raw = copy.deepcopy(base)
    raw["sampling"].update({"D_max": 4, "M_max": 3, "m_depth_schedule": [3, 2, 1]})
    cfg = LabelingConfig.model_validate(raw)
    assert cfg.sampling.m_depth_schedule == [3, 2, 1]
    # Too short: needs at least D_max-1 entries.
    raw = copy.deepcopy(base)
    raw["sampling"].update({"D_max": 4, "M_max": 3, "m_depth_schedule": [3, 2]})
    with pytest.raises(ValidationError, match="at least D_max-1"):
        LabelingConfig.model_validate(raw)
    # Out of range [1, M_max].
    for bad in ([3, 0, 1], [3, 4, 1]):
        raw = copy.deepcopy(base)
        raw["sampling"].update({"D_max": 4, "M_max": 3, "m_depth_schedule": bad})
        with pytest.raises(ValidationError, match=r"within \[1, M_max\]"):
            LabelingConfig.model_validate(raw)


def test_other_schema_validations():
    base = config_to_dict(make_config(5))
    # projection m_eff < 1
    raw = copy.deepcopy(base)
    raw["projection"]["m_eff"] = 0.9
    with pytest.raises(ValidationError, match="m_eff"):
        LabelingConfig.model_validate(raw)
    # dedup retention in (0, 1]
    raw = copy.deepcopy(base)
    raw["projection"]["dedup_retention"] = 0.0
    with pytest.raises(ValidationError, match="dedup_retention"):
        LabelingConfig.model_validate(raw)
    # quota must be >= 1
    raw = copy.deepcopy(base)
    raw["dedup"]["max_pairs_per_root"] = 0
    with pytest.raises(ValidationError, match=">= 1"):
        LabelingConfig.model_validate(raw)
    # jaccard in (0, 1]
    raw = copy.deepcopy(base)
    raw["dedup"]["near_dup_jaccard"] = 1.2
    with pytest.raises(ValidationError, match="near_dup_jaccard"):
        LabelingConfig.model_validate(raw)
    # sqlite tools require a db_path
    raw = copy.deepcopy(base)
    raw["tools"] = {"kind": "sqlite"}
    with pytest.raises(ValidationError, match="db_path"):
        LabelingConfig.model_validate(raw)
    # eval_fraction must be < 1
    raw = copy.deepcopy(base)
    raw["data"]["eval_fraction"] = 1.0
    with pytest.raises(ValidationError, match="eval_fraction"):
        LabelingConfig.model_validate(raw)
    # cascade threshold range
    raw = copy.deepcopy(base)
    raw["cascade"] = {"mode": "screen", "screen_min_p_pre": 1.0}
    with pytest.raises(ValidationError, match="screen_min_p_pre"):
        LabelingConfig.model_validate(raw)
    # roots_total/workers/target positive
    raw = copy.deepcopy(base)
    raw["run"]["workers"] = 0
    with pytest.raises(ValidationError, match=">= 1"):
        LabelingConfig.model_validate(raw)
    # invalid tokenizer kind
    raw = copy.deepcopy(base)
    raw["tokenizer"]["kind"] = "tiktoken"
    with pytest.raises(ValidationError):
        LabelingConfig.model_validate(raw)
    # invalid provider
    raw = copy.deepcopy(base)
    raw["models"]["default"]["provider"] = "anthropic"
    with pytest.raises(ValidationError):
        LabelingConfig.model_validate(raw)


def test_config_hash_is_stable_and_sensitive():
    cfg = make_config(5)
    h1 = config_hash(cfg)
    h2 = config_hash(LabelingConfig.model_validate(config_to_dict(cfg)))
    assert h1 == h2
    raw = config_to_dict(cfg)
    raw["sampling"]["K"] = 9
    assert config_hash(LabelingConfig.model_validate(raw)) != h1
    raw = config_to_dict(cfg)
    raw["run"]["seed"] = 7
    assert config_hash(LabelingConfig.model_validate(raw)) != h1
    # gate_mode is part of the hash (accuracy_first cannot reuse a strict run dir).
    raw = config_to_dict(cfg)
    raw["sampling"]["gate_mode"] = "accuracy_first"
    assert config_hash(LabelingConfig.model_validate(raw)) != h1


def test_model_role_overrides_and_defaults():
    raw = config_to_dict(make_config(5))
    raw["models"]["orchestrator"] = {"provider": "openai", "model": "orch-model"}
    raw["models"]["solver"] = {"provider": "openai", "model": "solver-model", "input_usd_per_mtok": 0.1}
    cfg = LabelingConfig.model_validate(raw)
    assert cfg.model_for("orchestrator").model == "orch-model"
    assert cfg.model_for("solver").model == "solver-model"
    assert cfg.model_for("solver").input_usd_per_mtok == 0.1
    # Unspecified roles fall back to default.
    assert cfg.model_for("subagent").model == "mock-70b"
    assert cfg.model_for("screening").model == "mock-70b"


def test_load_config_rejects_non_mapping_yaml(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)


# ----------------------------------------- env expansion / deploy overlays


def test_env_expansion_and_missing_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MAS_TEST_MODEL", "org/model-x")
    monkeypatch.setenv("MAS_TEST_URLS", "http://127.0.0.1:9000/v1, http://127.0.0.1:9001/v1")
    raw = config_to_dict(make_config(5))
    raw["models"]["default"].update(
        {
            "provider": "openai",
            "model": "${MAS_TEST_MODEL}",
            "base_url": None,
            "base_urls": None,
            "endpoint": None,
        }
    )
    raw["llm"] = {
        "endpoints": {
            "pool": {
                "base_urls": "${MAS_TEST_URLS}",
                "api_key_env": "${MAS_TEST_KEY_ENV:-VLLM_API_KEY}",
            }
        },
        "default_endpoint": "pool",
    }
    path = tmp_path / "env.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(path)
    assert cfg.models.default.model == "org/model-x"
    assert cfg.llm.default_endpoint == "pool"
    assert cfg.llm.endpoints["pool"].base_urls == [
        "http://127.0.0.1:9000/v1",
        "http://127.0.0.1:9001/v1",
    ]
    assert cfg.llm.endpoints["pool"].api_key_env == "VLLM_API_KEY"

    # A missing variable without a default is an explicit load error naming it.
    monkeypatch.delenv("MAS_TEST_MISSING_VAR", raising=False)
    raw["models"]["default"]["model"] = "${MAS_TEST_MISSING_VAR}"
    bad = tmp_path / "bad_env.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="MAS_TEST_MISSING_VAR"):
        load_config(bad)
    # Providing the variable resolves it.
    monkeypatch.setenv("MAS_TEST_MISSING_VAR", "org/other-model")
    assert load_config(bad).models.default.model == "org/other-model"

    # For ${VAR:-default}, an empty variable uses the default (shell :-).
    monkeypatch.setenv("MAS_TEST_EMPTY_VAR", "")
    raw_empty = copy.deepcopy(raw)
    raw_empty["models"]["default"]["model"] = "${MAS_TEST_EMPTY_VAR:-fallback-model}"
    empty_path = tmp_path / "empty_env.yaml"
    empty_path.write_text(yaml.safe_dump(raw_empty), encoding="utf-8")
    assert load_config(empty_path).models.default.model == "fallback-model"


def test_shipped_deploy_overlay_is_runtime_only_and_roles_merge(monkeypatch):
    from mas_labeling.config import runtime_hash, science_hash

    for name in ("VLLM_BASE_URLS", "MODEL_ID", "SCREENING_MODEL_ID"):
        monkeypatch.delenv(name, raising=False)
    base_path = ROOT / "configs" / "browsecomp_strict_a100.yaml"
    deploy_path = ROOT / "configs" / "deploy" / "a100_8gpu.yaml"
    base = load_config(base_path)
    deployed = load_config(base_path, deploy=deploy_path)
    assert base.models.default.model == "replace-with-orchestrator-model"
    assert base.llm.endpoints["local"].base_urls == ["http://127.0.0.1:8000/v1"]
    assert deployed.run.workers == 32
    assert deployed.llm.endpoints["local"].base_urls == [
        "http://127.0.0.1:8000/v1",
        "http://127.0.0.1:8001/v1",
        "http://127.0.0.1:8002/v1",
        "http://127.0.0.1:8003/v1",
    ]
    assert deployed.llm.endpoints["local"].max_concurrency == 96
    assert deployed.llm.max_concurrency == 256
    assert deployed.storage.busy_timeout == 60.0
    assert science_hash(base) == science_hash(deployed)
    assert runtime_hash(base) != runtime_hash(deployed)

    # Role overrides inherit models.default and only change their deltas.
    assert base.model_for("orchestrator").model == base.models.default.model
    assert base.model_for("orchestrator").max_tokens == 512
    assert base.model_for("subagent").timeout == 240.0
    assert base.model_for("screening").input_usd_per_mtok == 0.02
    assert base.model_for("screening").model == "replace-with-screening-model"
    judge = base.model_for("judge")
    assert judge.model == base.models.default.model
    assert judge.max_tokens == 64 and judge.temperature == 0.0

    monkeypatch.setenv("MODEL_ID", "org/ckpt")
    monkeypatch.setenv("SCREENING_MODEL_ID", "org/screen-ckpt")
    monkeypatch.setenv("VLLM_BASE_URLS", "http://a:1/v1,http://b:2/v1")
    cfg = load_config(base_path)
    assert cfg.models.default.model == "org/ckpt"
    assert cfg.model_for("solver").model == "org/ckpt"
    assert cfg.model_for("screening").model == "org/screen-ckpt"
    assert cfg.tokenizer.model_id == "org/ckpt"
    assert cfg.llm.endpoints["local"].base_urls == ["http://a:1/v1", "http://b:2/v1"]


# ------------------------------------------------ role merge / temperature


def test_role_temperature_defaults_and_judge_merge():
    cfg = make_config(
        5,
        models={
            "default": {"provider": "mock", "model": "m", "temperature": None},
            "solver": {"temperature": 0.15},
        },
    )
    assert cfg.temperature_for("solver") == pytest.approx(0.15)
    assert cfg.temperature_for("orchestrator") == pytest.approx(0.7)
    assert cfg.temperature_for("judge", default=0.0) == 0.0
    assert cfg.temperature_for("judge") == 0.0

    # Judge without an explicit judge block stays at 0 even when it reuses a
    # warm orchestrator model.
    raw = config_to_dict(make_config(5))
    raw["models"]["orchestrator"] = {"temperature": 0.3}
    warm = LabelingConfig.model_validate(raw)
    assert warm.model_for("judge").temperature == pytest.approx(0.3)  # inherits role model config
    assert warm.temperature_for("judge", default=0.0) == 0.0
    assert warm.temperature_for("judge") == 0.0

    raw = config_to_dict(make_config(5))
    raw["models"]["judge"] = {"model": "judge-x"}
    judge = LabelingConfig.model_validate(raw).model_for("judge")
    assert judge.model == "judge-x"
    assert judge.max_tokens == 64 and judge.temperature == 0.0
    assert judge.provider == "mock"  # inherited from models.default

    raw = config_to_dict(make_config(5))
    raw["models"]["judge"] = {"model": "judge-y", "max_tokens": 128, "temperature": 0.2}
    judge2 = LabelingConfig.model_validate(raw).model_for("judge")
    assert judge2.model == "judge-y" and judge2.max_tokens == 128
    assert judge2.temperature == pytest.approx(0.2)


def test_role_endpoint_selector_merge_drops_conflicting_inherited_selector():
    raw = config_to_dict(make_config(5))
    raw["models"]["default"].update(
        {"provider": "openai", "model": "m", "base_url": "http://127.0.0.1:8000/v1"}
    )
    raw["llm"] = {
        "endpoints": {
            "alt": {"base_urls": "http://127.0.0.1:9000/v1,http://127.0.0.1:9001/v1"}
        }
    }
    raw["models"]["orchestrator"] = {"endpoint": "alt"}
    cfg = LabelingConfig.model_validate(raw)
    orch = cfg.model_for("orchestrator")
    assert orch.base_url is None and orch.endpoint == "alt"
    assert cfg.model_for("subagent").base_url == "http://127.0.0.1:8000/v1"

    raw = config_to_dict(make_config(5))
    raw["models"]["default"].update(
        {
            "provider": "openai",
            "model": "m",
            "base_url": None,
            "base_urls": ["http://127.0.0.1:8001/v1", "http://127.0.0.1:8002/v1"],
        }
    )
    raw["models"]["solver"] = {"base_url": "http://127.0.0.1:9000/v1"}
    cfg2 = LabelingConfig.model_validate(raw)
    solver = cfg2.model_for("solver")
    assert solver.base_url == "http://127.0.0.1:9000/v1" and solver.base_urls is None

    raw["models"]["orchestrator"] = {"endpoint": "missing"}
    with pytest.raises(ValidationError, match="not defined"):
        LabelingConfig.model_validate(raw)


def test_endpoint_registry_and_default_endpoint_validation():
    raw = config_to_dict(make_config(5))
    raw["llm"] = {"default_endpoint": "missing", "endpoints": {}}
    with pytest.raises(ValidationError, match="default_endpoint"):
        LabelingConfig.model_validate(raw)
    raw["llm"] = {"endpoints": {"local": {"base_urls": "   "}}}
    with pytest.raises(ValidationError, match="base_urls"):
        LabelingConfig.model_validate(raw)
    raw["llm"] = {"endpoints": {"local": {"base_urls": ["http://x/v1"], "max_concurrency": 0}}}
    with pytest.raises(ValidationError, match="max_concurrency"):
        LabelingConfig.model_validate(raw)


# -------------------------------------------------- science / runtime split


def _split_base_raw():
    raw = config_to_dict(make_config(5, tools={"kind": "sqlite", "db_path": "data/x.sqlite3"}))
    raw["models"]["default"]["base_url"] = "http://127.0.0.1:8000/v1"
    raw["models"]["default"]["api_key_env"] = "VLLM_API_KEY"
    return raw


def test_science_and_runtime_hash_split():
    from mas_labeling.config import runtime_hash, science_hash

    raw = _split_base_raw()
    cfg = LabelingConfig.model_validate(raw)
    science = science_hash(cfg)
    runtime = runtime_hash(cfg)

    runtime_mutations = [
        lambda r: r["run"].__setitem__("workers", 4),
        lambda r: r["run"].__setitem__("shard_count", 2),
        lambda r: r["run"].__setitem__("claim_lease_seconds", 60),
        lambda r: r["run"].__setitem__("root_max_attempts", 2),
        lambda r: r["run"].__setitem__("require_projection_pass", True),
        lambda r: r["run"].__setitem__("max_solver_samples", 123),
        lambda r: r["run"].__setitem__("max_labeling_usd", 9.0),
        lambda r: r["run"].__setitem__("max_labeling_tokens", 999),
        lambda r: r["llm"].__setitem__("max_concurrency", 8),
        lambda r: r["llm"].__setitem__("requests_per_minute", 5),
        lambda r: r["llm"].__setitem__("format_retries", 3),
        lambda r: r["llm"].update(
            {
                "default_endpoint": "pool",
                "endpoints": {"pool": {"base_urls": "http://127.0.0.1:9000/v1"}},
            }
        ),
        lambda r: r["models"]["default"].__setitem__(
            "base_url", "http://127.0.0.1:9001/v1"
        ),
        lambda r: r["models"]["default"].__setitem__("timeout", 30.0),
        lambda r: r["models"]["default"].__setitem__("max_retries", 1),
        lambda r: r["models"]["default"].__setitem__("api_key_env", "OTHER_KEY"),
        lambda r: r["tools"].__setitem__("db_path", "data/other.sqlite3"),
        lambda r: r["tools"].__setitem__("cache", False),
        lambda r: r["data"].__setitem__("roots_path", "data/other/roots.jsonl"),
        lambda r: r["data"].__setitem__("gold_path", "data/other/gold.jsonl"),
        lambda r: r["tokenizer"].__setitem__("local_files_only", True),
        lambda r: r["storage"].__setitem__("busy_timeout", 5.0),
    ]
    for mutate in runtime_mutations:
        mutated = copy.deepcopy(raw)
        mutate(mutated)
        other = LabelingConfig.model_validate(mutated)
        assert science_hash(other) == science, mutated
        assert runtime_hash(other) != runtime, mutated

    science_mutations = [
        lambda r: r["sampling"].__setitem__("K", 9),
        lambda r: r["sampling"].__setitem__("gate_mode", "accuracy_first"),
        lambda r: r["dedup"].__setitem__("exact", False),
        lambda r: r["tools"].__setitem__("top_k", 6),
        lambda r: r["tools"].__setitem__("max_top_k", 7),
        lambda r: r["tools"].__setitem__("snippet_chars", 500),
        lambda r: r["tools"].__setitem__("snippet_tokens", 50),
        lambda r: r["tools"].__setitem__("min_read_chars", 120),
        lambda r: r["tools"].__setitem__("read_chars", 2000),
        lambda r: r["tools"].__setitem__("max_search_terms", 10),
        lambda r: r["tools"].__setitem__("finalize_grace_steps", 4),
        lambda r: r["tools"].__setitem__("flat_score_fanout", True),
        lambda r: r["tools"].__setitem__("read_zero_offset_tail_chars", 300),
        lambda r: r["models"]["default"].__setitem__("model", "other-model"),
        lambda r: r["models"]["default"].__setitem__("max_tokens", 2048),
        lambda r: r["models"]["default"].__setitem__("temperature", 0.2),
        lambda r: r["models"]["default"].__setitem__("top_p", 0.9),
        lambda r: r["models"]["default"].__setitem__("input_usd_per_mtok", 0.5),
        lambda r: r["models"]["default"].__setitem__("extra_body", {"x": 1}),
        lambda r: r["models"].__setitem__("judge", {"max_tokens": 128}),
        lambda r: r["data"].__setitem__("split_salt", "other-salt"),
        lambda r: r["data"].__setitem__("eval_fraction", 0.1),
        lambda r: r["cascade"].__setitem__("mode", "screen"),
        lambda r: r["tokenizer"].__setitem__("model_id", "org/other-tokenizer"),
    ]
    for mutate in science_mutations:
        mutated = copy.deepcopy(raw)
        mutate(mutated)
        other = LabelingConfig.model_validate(mutated)
        assert science_hash(other) != science, mutated
