"""Configuration schema and YAML loading.

Every scientific parameter is configurable here.  Hard limits are not hidden in
the engine: if the PI wants accuracy_first, a deeper tree, a different budget,
or a screening cascade, it must be an explicit config field and is logged in
the run manifest.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .projection import TokenProfile


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunConfig(_Strict):
    name: str = "labeling-run"
    seed: int = 42
    target_pairs: int = 10_000
    roots_total: int = 830
    workers: int = 8
    shard_count: int = 1
    claim_lease_seconds: int = 300
    root_max_attempts: int = 1
    require_projection_pass: bool = True
    max_solver_samples: int | None = None
    max_labeling_usd: float | None = None
    max_labeling_tokens: int | None = None

    @field_validator("workers", "shard_count", "roots_total", "target_pairs", "root_max_attempts")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be >= 1")
        return value


class SamplingConfig(_Strict):
    K: int = 10
    N: int = 8
    tau: float = 0.7
    alpha: float = 0.5
    eps_ig: float = 0.05
    p_min: float = 0.6
    p_stop: float = 0.9
    delta_tie: float = 0.05
    M_max: int = 3
    D_max: int = 5
    B: int = 1200
    gate_mode: Literal["strict", "accuracy_first"] = "strict"
    m_depth_schedule: list[int] | None = None
    early_stop_infeasible: bool = True

    @field_validator("K", "N", "M_max", "D_max")
    @classmethod
    def _int_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be >= 1")
        return value

    @field_validator("alpha")
    @classmethod
    def _alpha_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("alpha must be > 0 (Laplace smoothing is mandatory)")
        return value

    @field_validator("p_min", "p_stop")
    @classmethod
    def _prob(cls, value: float) -> float:
        if not 0.0 < value < 1.0:
            raise ValueError("must be inside (0, 1)")
        return value

    @model_validator(mode="after")
    def _schedule(self) -> "SamplingConfig":
        if self.D_max < 2:
            raise ValueError("D_max must be >= 2 (root depth is 1)")
        if self.B < 0:
            raise ValueError("B must be >= 0")
        if self.eps_ig < 0:
            raise ValueError("eps_ig must be >= 0")
        if not 0.0 < self.tau <= 2.0:
            raise ValueError("tau must be in (0, 2]")
        if self.m_depth_schedule is not None:
            if len(self.m_depth_schedule) < self.D_max - 1:
                raise ValueError(
                    f"m_depth_schedule must have at least D_max-1={self.D_max - 1} entries"
                )
            for value in self.m_depth_schedule:
                if not 1 <= value <= self.M_max:
                    raise ValueError("m_depth_schedule entries must be within [1, M_max]")
        return self


class DedupConfig(_Strict):
    exact: bool = True
    near_duplicate: bool = True
    near_dup_jaccard: float = 0.9
    # Per-root diversity quota.  500 is above the maximum number of pairs a
    # full strict tree can produce under any supported config (D<=6, M<=3,
    # B<=1500), so the default never truncates the theoretical tree; lower it
    # explicitly to enforce a tighter per-root diversity quota.
    max_pairs_per_root: int = 500
    near_dup_shingle_size: int = 3

    @field_validator("max_pairs_per_root")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be >= 1")
        return value

    @field_validator("near_dup_jaccard")
    @classmethod
    def _jaccard(cls, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise ValueError("near_dup_jaccard must be in (0, 1]")
        return value


class ModelConfig(_Strict):
    provider: Literal["mock", "openai"] = "mock"
    model: str = "mock-70b"
    base_url: str | None = None
    api_key_env: str | None = None
    max_tokens: int = 1024
    timeout: float = 180.0
    max_retries: int = 4
    top_p: float = 1.0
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


class ModelsConfig(_Strict):
    default: ModelConfig = Field(default_factory=ModelConfig)
    orchestrator: ModelConfig | None = None
    subagent: ModelConfig | None = None
    solver: ModelConfig | None = None
    screening: ModelConfig | None = None
    judge: ModelConfig | None = None

    def for_role(self, role: str) -> ModelConfig:
        if role in {"orchestrator", "subagent", "solver", "screening", "judge"}:
            override = getattr(self, role)
            if override is not None:
                return override
        if role == "judge":
            # The judge uses the same model as the orchestrator/subagent when
            # no explicit judge model is configured.
            if self.orchestrator is not None:
                return self.orchestrator
        return self.default


class LLMConfig(_Strict):
    max_concurrency: int = 64
    role_concurrency: dict[str, int] = Field(
        default_factory=lambda: {
            "orchestrator": 16,
            "subagent": 32,
            "solver": 64,
            "judge": 64,
        }
    )
    requests_per_minute: int = 600
    tokens_per_minute: int | None = None
    format_retries: int = 1
    backoff_base_seconds: float = 1.0
    backoff_max_seconds: float = 30.0

    @field_validator("max_concurrency", "requests_per_minute")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be >= 1")
        return value


class TokenizerConfig(_Strict):
    kind: Literal["simple", "hf"] = "simple"
    model_id: str | None = None
    revision: str | None = None
    local_files_only: bool = False
    trust_remote_code: bool = False

    @model_validator(mode="after")
    def _hf_model_id(self) -> "TokenizerConfig":
        if self.kind == "hf" and not self.model_id:
            raise ValueError("tokenizer.model_id is required for kind=hf")
        return self


class ToolsConfig(_Strict):
    kind: Literal["none", "sqlite"] = "none"
    db_path: str | None = None
    corpus_version: str | None = None
    top_k: int = 5
    snippet_chars: int = 700
    read_chars: int = 2400
    max_tool_rounds: int = 4
    cache: bool = True

    @model_validator(mode="after")
    def _sqlite(self) -> "ToolsConfig":
        if self.kind == "sqlite" and not self.db_path:
            raise ValueError("tools.db_path is required for kind=sqlite")
        if self.top_k < 1 or self.max_tool_rounds < 0:
            raise ValueError("invalid tool limits")
        return self


class DataConfig(_Strict):
    roots_path: str = "data/roots.jsonl"
    gold_path: str = "data/gold.jsonl"
    eval_fraction: float = 0.2
    split_salt: str = "browsecomp-plus-labeling-v1"

    @field_validator("eval_fraction")
    @classmethod
    def _frac(cls, value: float) -> float:
        if not 0.0 <= value < 1.0:
            raise ValueError("eval_fraction must be in [0, 1)")
        return value


class CascadeConfig(_Strict):
    """Optional safe model cascade.

    "off" uses one fixed solver and all K samples are from that solver.
    "screen" runs a cheap screening baseline first and prunes a node only when
    the screening model's baseline is below `screen_min_p_pre`.  Screening
    samples never enter exported metrics; every kept node recomputes baseline
    and all post measurements from scratch with the configured strong solver.
    A screening false negative can reduce yield, never corrupt p-hat, so the
    projection gate must use the measured screen retention factor.
    """

    mode: Literal["off", "screen"] = "off"
    screen_min_p_pre: float = 0.25

    @field_validator("screen_min_p_pre")
    @classmethod
    def _screen_threshold(cls, value: float) -> float:
        if not 0.0 <= value < 1.0:
            raise ValueError("screen_min_p_pre must be in [0, 1)")
        return value


class ProjectionGateConfig(_Strict):
    m_eff: float = 1.5
    dedup_retention: float = 1.0
    token_profile: TokenProfile = Field(default_factory=TokenProfile)

    @field_validator("m_eff")
    @classmethod
    def _m(cls, value: float) -> float:
        if value < 1.0:
            raise ValueError("m_eff must be >= 1")
        return value

    @field_validator("dedup_retention")
    @classmethod
    def _retention(cls, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise ValueError("dedup_retention must be in (0, 1]")
        return value


class LabelingConfig(_Strict):
    run: RunConfig = Field(default_factory=RunConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    cascade: CascadeConfig = Field(default_factory=CascadeConfig)
    projection: ProjectionGateConfig = Field(default_factory=ProjectionGateConfig)

    def model_for(self, role: str) -> ModelConfig:
        return self.models.for_role(role)


def load_config(path: str | Path) -> LabelingConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    return LabelingConfig.model_validate(raw)


def config_to_dict(config: LabelingConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")


def config_hash(config: LabelingConfig) -> str:
    from .utils import sha256_json

    return sha256_json(config_to_dict(config))
