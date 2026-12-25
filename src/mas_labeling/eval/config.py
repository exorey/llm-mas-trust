"""Evaluation configuration: 7 methods x 5 trust conditions = 35 configs.

The default matrix combines the seven comparisons from RESEARCH_PROPOSAL.md §5
(Direct SAS, Base MAS, Prompt-only MAS, Orchestrator-only SFT, Subagent-only
SFT, Joint SFT without IG, Joint SFT with IG) with five evidence/trust
conditions implemented by the evaluation tool layer:

  full             full fixed corpus (gold + evidence + hard negatives)
  gold_only        only verified gold/evidence documents are returned
  distractors_only gold/evidence documents suppressed; other documents remain
  shuffled         tools return another held-out root's retrieval results
  empty            tools return no results (missing evidence)

The matrix is fully configurable: replace `methods` and/or `conditions` to run
any subset or a different sweep.  The default is exactly 35 configurations.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..config import ToolsConfig
from ..utils import sha256_json


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvalModelConfig(_Strict):
    provider: Literal["mock", "openai"] = "mock"
    model: str = "mock-70b"
    base_url: str | None = None
    api_key_env: str | None = None
    max_tokens: int = 512
    timeout: float = 180.0
    max_retries: int = 4
    top_p: float = 1.0
    temperature: float = 0.0
    response_format_json: bool = True
    input_usd_per_mtok: float = 0.0
    output_usd_per_mtok: float = 0.0
    extra_body: dict[str, Any] | None = None

    @field_validator("max_tokens")
    @classmethod
    def _max_tokens(cls, value: int) -> int:
        if value < 1:
            raise ValueError("max_tokens must be >= 1")
        return value


class EvalModelsConfig(_Strict):
    default: EvalModelConfig = Field(default_factory=EvalModelConfig)
    orchestrator: EvalModelConfig | None = None
    subagent: EvalModelConfig | None = None
    direct: EvalModelConfig | None = None
    judge: EvalModelConfig | None = None

    def for_role(self, role: str) -> EvalModelConfig:
        if role in {"orchestrator", "subagent", "direct", "judge"}:
            override = getattr(self, role)
            if override is not None:
                return override
        if role == "judge":
            # The judge uses the same model as the orchestrator/subagent when
            # no explicit judge model is configured.
            if self.orchestrator is not None:
                return self.orchestrator
        return self.default


class EvalRunConfig(_Strict):
    name: str = "eval-run"
    seed: int = 42
    workers: int = 4
    max_rounds: int = 2
    max_tool_rounds: int = 4
    temperature: float = 0.0
    requests_per_minute: int = 600
    max_concurrency: int = 64
    format_retries: int = 1
    record_dialog: bool = True
    record_traces: bool = False
    report_forced_final: bool = True

    @field_validator("workers", "max_rounds", "max_tool_rounds", "format_retries")
    @classmethod
    def _non_negative_int(cls, value: int) -> int:
        if value < 0:
            raise ValueError("must be >= 0")
        return value

    @field_validator("workers", "requests_per_minute", "max_concurrency")
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be >= 1")
        return value

    @field_validator("temperature")
    @classmethod
    def _temperature(cls, value: float) -> float:
        if not 0.0 <= value <= 2.0:
            raise ValueError("temperature must be in [0, 2]")
        return value


class MethodSpec(_Strict):
    name: str
    kind: Literal["direct_sas", "mas"] = "mas"
    prompt_style: Literal["base", "prompt_only", "sft_no_ig", "sft_ig"] = "base"
    mock_profile: Literal[
        "direct_sas",
        "base",
        "prompt_only",
        "orchestrator_sft",
        "subagent_sft",
        "joint_sft_no_ig",
        "joint_sft_ig",
    ] = "base"
    orchestrator_model: EvalModelConfig | None = None
    subagent_model: EvalModelConfig | None = None
    description: str = ""

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("method name must be non-empty without whitespace")
        return value


class ConditionSpec(_Strict):
    name: str
    kind: Literal["full", "gold_only", "distractors_only", "shuffled", "empty"]
    evidence_available: bool
    description: str = ""

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("condition name must be non-empty without whitespace")
        return value


def default_methods() -> list[MethodSpec]:
    return [
        MethodSpec(
            name="direct_sas",
            kind="direct_sas",
            prompt_style="base",
            mock_profile="direct_sas",
            description="Direct single-agent SAS: one model searches and answers directly.",
        ),
        MethodSpec(
            name="base_mas",
            kind="mas",
            prompt_style="base",
            mock_profile="base",
            description="Base two-role MAS (no SFT), free ASK/ANSWER choice.",
        ),
        MethodSpec(
            name="prompt_only_mas",
            kind="mas",
            prompt_style="prompt_only",
            mock_profile="prompt_only",
            description="Prompt-only MAS: shared instruction to ask only for missing info.",
        ),
        MethodSpec(
            name="orchestrator_sft",
            kind="mas",
            prompt_style="sft_ig",
            mock_profile="orchestrator_sft",
            description="Orchestrator-only SFT; base subagent.",
        ),
        MethodSpec(
            name="subagent_sft",
            kind="mas",
            prompt_style="base",
            mock_profile="subagent_sft",
            description="Subagent-only SFT; base orchestrator.",
        ),
        MethodSpec(
            name="joint_sft_no_ig",
            kind="mas",
            prompt_style="sft_no_ig",
            mock_profile="joint_sft_no_ig",
            description="Joint SFT selected by success + cost without IG.",
        ),
        MethodSpec(
            name="joint_sft_ig",
            kind="mas",
            prompt_style="sft_ig",
            mock_profile="joint_sft_ig",
            description="Joint SFT selected by the full strict accuracy + IG + cost rule.",
        ),
    ]


def default_conditions() -> list[ConditionSpec]:
    return [
        ConditionSpec(
            name="full",
            kind="full",
            evidence_available=True,
            description="Full fixed corpus through normal search/read tools.",
        ),
        ConditionSpec(
            name="gold_only",
            kind="gold_only",
            evidence_available=True,
            description="Tools return only verified gold/evidence documents.",
        ),
        ConditionSpec(
            name="distractors_only",
            kind="distractors_only",
            evidence_available=False,
            description="Gold/evidence documents suppressed; other corpus documents remain.",
        ),
        ConditionSpec(
            name="shuffled",
            kind="shuffled",
            evidence_available=False,
            description="Tools return retrieval results for another held-out root.",
        ),
        ConditionSpec(
            name="empty",
            kind="empty",
            evidence_available=False,
            description="Tools return no results: missing evidence.",
        ),
    ]


class EvalConfig(_Strict):
    run: EvalRunConfig = Field(default_factory=EvalRunConfig)
    data_dir: str = "data/browsecomp"
    out_dir: str = "reports/eval"
    tools: ToolsConfig = Field(
        default_factory=lambda: ToolsConfig(kind="sqlite", db_path="data/browsecomp/corpus.sqlite3")
    )
    models: EvalModelsConfig = Field(default_factory=EvalModelsConfig)
    methods: list[MethodSpec] = Field(default_factory=default_methods)
    conditions: list[ConditionSpec] = Field(default_factory=default_conditions)
    # Optional private eval-only mapping {"root_uid":..., "gold_docids":[...]}.
    # Required for gold_only / distractors_only with a real corpus; mock runs
    # derive it from the deterministic mock doc ids.
    eval_evidence_path: str | None = None

    @model_validator(mode="after")
    def _unique(self) -> "EvalConfig":
        if not self.methods:
            raise ValueError("at least one evaluation method is required")
        if not self.conditions:
            raise ValueError("at least one evaluation condition is required")
        mnames = [m.name for m in self.methods]
        cnames = [c.name for c in self.conditions]
        if len(mnames) != len(set(mnames)):
            raise ValueError("duplicate method names")
        if len(cnames) != len(set(cnames)):
            raise ValueError("duplicate condition names")
        return self

    @property
    def n_matrix_configs(self) -> int:
        return len(self.methods) * len(self.conditions)

    def matrix(self) -> list[dict[str, Any]]:
        cells: list[dict[str, Any]] = []
        for method in self.methods:
            for condition in self.conditions:
                cells.append(
                    {
                        "config_id": f"{method.name}__{condition.name}",
                        "method": method.name,
                        "method_kind": method.kind,
                        "prompt_style": method.prompt_style,
                        "mock_profile": method.mock_profile,
                        "condition": condition.name,
                        "condition_kind": condition.kind,
                        "evidence_available": condition.evidence_available,
                    }
                )
        return cells

    def needed_gold_mapping(self) -> bool:
        """Whether the selected matrix needs an eval-only gold-doc mapping.

        `gold_only` and `distractors_only` are defined in terms of verified gold
        documents.  For the deterministic mock corpus the mapping is derivable
        (`mock-00001` -> `doc-00001`); for a real corpus the PI must supply
        `eval_evidence_path` (eval roots only).
        """
        return any(c.kind in {"gold_only", "distractors_only"} for c in self.conditions)

    def uses_mock(self) -> bool:
        if self.models.default.provider == "mock":
            return True
        for method in self.methods:
            for model in (method.orchestrator_model, method.subagent_model):
                if model is not None and model.provider == "mock":
                    return True
        return False


def load_eval_config(path: str | Path) -> EvalConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("eval config root must be a mapping")
    return EvalConfig.model_validate(raw)


def eval_config_to_dict(config: EvalConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")


def eval_config_hash(config: EvalConfig) -> str:
    return sha256_json(eval_config_to_dict(config))
