"""Held-out evaluation harness (separate from the labeling database)."""
from .config import (
    ConditionSpec,
    EvalConfig,
    EvalModelConfig,
    EvalModelsConfig,
    EvalRunConfig,
    MethodSpec,
    default_conditions,
    default_methods,
    eval_config_hash,
    eval_config_to_dict,
    load_eval_config,
)
from .conditions import ConditionedCorpus, derive_mock_evidence_map, load_eval_evidence_map
from .prompts import EvalPrompts
from .report import (
    build_eval_report,
    eval_episodes_content_hash,
    render_eval_markdown,
)
from .runner import run_eval

__all__ = [
    "ConditionSpec",
    "ConditionedCorpus",
    "EvalConfig",
    "EvalModelConfig",
    "EvalModelsConfig",
    "EvalPrompts",
    "EvalRunConfig",
    "MethodSpec",
    "build_eval_report",
    "default_conditions",
    "default_methods",
    "derive_mock_evidence_map",
    "eval_config_hash",
    "eval_config_to_dict",
    "eval_episodes_content_hash",
    "load_eval_config",
    "load_eval_evidence_map",
    "render_eval_markdown",
    "run_eval",
]
