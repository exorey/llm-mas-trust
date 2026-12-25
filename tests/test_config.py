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
