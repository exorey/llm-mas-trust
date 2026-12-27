"""Configuration schema, YAML loading, and science/runtime hashing.

Every scientific parameter is configurable here.  Hard limits are not hidden in
the engine: if the PI wants accuracy_first, a deeper tree, a different budget,
or a screening cascade, it must be an explicit config field and is logged in
the run manifest.

Operational/deployment settings (vLLM endpoints, workers, concurrency, rate
limits, timeouts, retries, caps, storage busy timeout) are separated from the
scientific config so that a run can be resumed after moving to more replicas or
more workers.  Changing scientific fields (sampling, dedup, model identity /
decoding / prices, tool semantics, split, cascade, tokenizer) is still refused
by the run manifest.
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .projection import TokenProfile

MODEL_ROLES = ("orchestrator", "subagent", "solver", "screening", "judge")

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

# Runtime-only paths inside the full config dump.  Everything else is science.
_RUNTIME_RUN_FIELDS = (
    "workers",
    "shard_count",
    "claim_lease_seconds",
    "root_max_attempts",
    "require_projection_pass",
    "max_solver_samples",
    "max_labeling_usd",
    "max_labeling_tokens",
)
_RUNTIME_MODEL_FIELDS = (
    "base_url",
    "base_urls",
    "endpoint",
    "api_key_env",
    "timeout",
    "max_retries",
)
_RUNTIME_TOKENIZER_FIELDS = ("local_files_only", "trust_remote_code")
_RUNTIME_TOOLS_FIELDS = ("db_path", "cache")
_RUNTIME_DATA_FIELDS = ("roots_path", "gold_path")

# Judge stays JSON-only and deterministic; these defaults are used when no
# explicit models.judge max_tokens/temperature is configured.
JUDGE_DEFAULT_MAX_TOKENS = 64
JUDGE_DEFAULT_TEMPERATURE = 0.0


def _expand_env(value: Any) -> Any:
    """Expand ${VAR} and ${VAR:-default} in string values (recursively).

    A variable set to the empty string counts as missing when a default is
    given (`:-` shell semantics), so blank entries in `.env` fall back safely.
    """
    if isinstance(value, str):
        def repl(match: re.Match[str]) -> str:
            name = match.group(1)
            default = match.group(2)
            env_value = os.environ.get(name)
            if env_value:
                return env_value
            if default is not None:
                return default
            if env_value is not None:
                return env_value
            raise ValueError(
                f"environment variable {name!r} is not set; "
                f"use ${{{name}:-default}} to provide a fallback"
            )

        return _ENV_RE.sub(repl, value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    return value


def _deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        out = copy.deepcopy(base)
        for key, value in override.items():
            if key in out and isinstance(out[key], dict) and isinstance(value, dict):
                out[key] = _deep_merge(out[key], value)
            else:
                out[key] = copy.deepcopy(value)
        return out
    return copy.deepcopy(override)


def _coerce_url_list(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        # Accept comma/whitespace-separated env values such as VLLM_URLS.
        return [part.strip() for part in re.split(r"[,\s]+", value) if part.strip()]
    return value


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

    @field_validator("claim_lease_seconds")
    @classmethod
    def _lease_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("claim_lease_seconds must be >= 1")
        return value

    @field_validator("max_solver_samples", "max_labeling_tokens")
    @classmethod
    def _cap_positive(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("must be >= 1 when set")
        return value

    @field_validator("max_labeling_usd")
    @classmethod
    def _usd_cap(cls, value: float | None) -> float | None:
        if value is not None and value < 0:
            raise ValueError("max_labeling_usd must be >= 0")
        return value


class StorageConfig(_Strict):
    busy_timeout: float = 30.0

    @field_validator("busy_timeout")
    @classmethod
    def _busy_timeout(cls, value: float) -> float:
        if value < 0:
            raise ValueError("storage.busy_timeout must be >= 0")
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


class EndpointConfig(_Strict):
    """A named pool of OpenAI-compatible replicas (e.g. vLLM data-parallel)."""

    base_urls: list[str]
    api_key_env: str | None = None
    max_concurrency: int | None = None

    @field_validator("base_urls", mode="before")
    @classmethod
    def _coerce_urls(cls, value: Any) -> Any:
        return _coerce_url_list(value)

    @field_validator("base_urls")
    @classmethod
    def _nonempty_urls(cls, value: list[str]) -> list[str]:
        out = [str(url).strip() for url in value if str(url).strip()]
        if not out:
            raise ValueError("base_urls must contain at least one URL")
        return out

    @field_validator("max_concurrency")
    @classmethod
    def _concurrency(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("max_concurrency must be >= 1")
        return value


class ModelConfig(_Strict):
    provider: Literal["mock", "openai"] = "mock"
    model: str = "mock-70b"
    base_url: str | None = None
    base_urls: list[str] | None = None
    endpoint: str | None = None
    api_key_env: str | None = None
    max_tokens: int = 1024
    temperature: float | None = None
    timeout: float = 180.0
    max_retries: int = 4
    top_p: float = 1.0
    response_format_json: bool = True
    input_usd_per_mtok: float = 0.0
    output_usd_per_mtok: float = 0.0
    extra_body: dict[str, Any] | None = None

    @field_validator("base_urls", mode="before")
    @classmethod
    def _coerce_urls(cls, value: Any) -> Any:
        return _coerce_url_list(value)

    @field_validator("base_urls")
    @classmethod
    def _nonempty_urls(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        out = [str(url).strip() for url in value if str(url).strip()]
        if not out:
            raise ValueError("base_urls must contain at least one URL when set")
        return out

    @model_validator(mode="after")
    def _endpoint_shape(self) -> "ModelConfig":
        if self.base_url and self.base_urls:
            raise ValueError("specify either base_url or base_urls, not both")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.temperature is not None and not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be in [0, 2]")
        if self.timeout <= 0:
            raise ValueError("timeout must be > 0")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        return self


class ModelsConfig(_Strict):
    default: ModelConfig = Field(default_factory=ModelConfig)
    orchestrator: ModelConfig | None = None
    subagent: ModelConfig | None = None
    solver: ModelConfig | None = None
    screening: ModelConfig | None = None
    judge: ModelConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def _merge_role_overrides(cls, data: Any) -> Any:
        """Merge a partial role override onto models.default.

        Existing configs that spell out every role keep working; new configs
        can put provider/model/prices/endpoints in models.default and only the
        role-specific deltas (max_tokens, timeout, ...) in each role.
        Programmatic ModelConfig instances are treated as complete configs.
        """
        if not isinstance(data, dict):
            return data
        out = dict(data)
        default = out.get("default")
        if isinstance(default, ModelConfig):
            base: dict[str, Any] = default.model_dump(mode="python")
        elif isinstance(default, dict):
            base = default
        else:
            base = {}
        endpoint_keys = ("base_url", "base_urls", "endpoint")
        for role in MODEL_ROLES:
            override = out.get(role)
            if not isinstance(override, dict):
                continue
            merged_base = copy.deepcopy(base)
            # Endpoint selectors are mutually exclusive: a role that switches
            # to a named endpoint / base_urls drops the inherited base_url, and
            # vice versa.
            for key in endpoint_keys:
                if key in override:
                    for other in endpoint_keys:
                        if other != key:
                            merged_base.pop(other, None)
            merged = _deep_merge(merged_base, override)
            if role == "judge":
                # Judge defaults stay JSON-only/64-token deterministic unless
                # explicitly overridden in the judge block.
                if "max_tokens" not in override:
                    merged["max_tokens"] = JUDGE_DEFAULT_MAX_TOKENS
                if "temperature" not in override:
                    merged["temperature"] = JUDGE_DEFAULT_TEMPERATURE
            out[role] = merged
        return out

    def for_role(self, role: str) -> ModelConfig:
        if role in set(MODEL_ROLES):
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
    endpoints: dict[str, EndpointConfig] = Field(default_factory=dict)
    default_endpoint: str | None = None
    # Default per-replica in-flight limit when an endpoint entry does not set
    # its own max_concurrency; also the fallback role concurrency limit.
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

    @field_validator("tokens_per_minute")
    @classmethod
    def _tpm_positive(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("tokens_per_minute must be >= 1 when set")
        return value

    @field_validator("role_concurrency")
    @classmethod
    def _role_limits(cls, value: dict[str, int]) -> dict[str, int]:
        for role, limit in value.items():
            if int(limit) < 1:
                raise ValueError(f"role_concurrency.{role} must be >= 1")
        return value

    @model_validator(mode="after")
    def _endpoints(self) -> "LLMConfig":
        if self.default_endpoint is not None and self.default_endpoint not in self.endpoints:
            raise ValueError(
                f"llm.default_endpoint={self.default_endpoint!r} is not defined in llm.endpoints"
            )
        for name in self.endpoints:
            if not str(name).strip():
                raise ValueError("llm.endpoints names must be non-empty")
        if self.format_retries < 0:
            raise ValueError("format_retries must be >= 0")
        if self.backoff_base_seconds < 0 or self.backoff_max_seconds < 0:
            raise ValueError("backoff seconds must be >= 0")
        return self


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
    # `top_k` is the default search fan-out and the default agent-request cap.
    top_k: int = 5
    # Optional higher hard cap for agent-requested top_k (and fanout results).
    max_top_k: int | None = None
    snippet_chars: int = 700
    # FTS5 snippet() token window; keep separate from the char truncation so
    # the observation size is fully configurable.
    snippet_tokens: int = 28
    read_chars: int = 2400
    min_read_chars: int = 100
    max_search_terms: int = 24
    max_tool_rounds: int = 4
    # Extra model turns after the tool budget is exhausted for the forced-final
    # correction/answer cycle (old hardcode was +3).
    finalize_grace_steps: int = 3
    cache: bool = True
    # H0 reading-mechanics knobs (defaults keep the original behavior):
    # if the top BM25 window is flat, expand search results up to fanout_top_k.
    flat_score_fanout: bool = False
    fanout_top_k: int = 32
    flat_score_window: int = 5
    flat_score_epsilon: float = 0.25
    # When > 0, read(offset=0) returns a head+tail window of the document.
    read_zero_offset_tail_chars: int = 0

    @model_validator(mode="after")
    def _sqlite(self) -> "ToolsConfig":
        if self.kind == "sqlite" and not self.db_path:
            raise ValueError("tools.db_path is required for kind=sqlite")
        if self.top_k < 1 or self.max_tool_rounds < 0:
            raise ValueError("invalid tool limits")
        if self.max_top_k is not None and self.max_top_k < 1:
            raise ValueError("max_top_k must be >= 1 when set")
        if self.max_top_k is not None and self.max_top_k < self.top_k:
            raise ValueError("max_top_k must be >= top_k")
        if self.snippet_chars < 1 or self.snippet_tokens < 1:
            raise ValueError("snippet_chars and snippet_tokens must be >= 1")
        if self.min_read_chars < 1 or self.read_chars < self.min_read_chars:
            raise ValueError("require read_chars >= min_read_chars >= 1")
        if self.max_search_terms < 1:
            raise ValueError("max_search_terms must be >= 1")
        if self.finalize_grace_steps < 1:
            raise ValueError("finalize_grace_steps must be >= 1")
        if self.fanout_top_k < 1 or self.flat_score_window < 1:
            raise ValueError("fanout_top_k and flat_score_window must be >= 1")
        if self.flat_score_epsilon < 0:
            raise ValueError("flat_score_epsilon must be >= 0")
        if self.read_zero_offset_tail_chars < 0:
            raise ValueError("read_zero_offset_tail_chars must be >= 0")
        return self

    @property
    def agent_max_top_k(self) -> int:
        return int(self.max_top_k if self.max_top_k is not None else self.top_k)

    @property
    def effective_fanout_top_k(self) -> int:
        if self.max_top_k is not None:
            return min(int(self.fanout_top_k), int(self.max_top_k))
        return int(self.fanout_top_k)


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
    storage: StorageConfig = Field(default_factory=StorageConfig)

    @model_validator(mode="after")
    def _check_model_endpoints(self) -> "LabelingConfig":
        names = set(self.llm.endpoints)
        for role in ("default", *MODEL_ROLES):
            mc = getattr(self.models, role)
            if mc is not None and mc.endpoint is not None and mc.endpoint not in names:
                raise ValueError(
                    f"models.{role}.endpoint={mc.endpoint!r} is not defined in llm.endpoints"
                )
        return self

    def model_for(self, role: str) -> ModelConfig:
        return self.models.for_role(role)

    def temperature_for(self, role: str, *, default: float | None = None) -> float:
        """Effective temperature for a role.

        Explicit per-role `temperature` wins; otherwise the sampling temperature
        `sampling.tau` (or `default` when supplied, e.g. 0 for the judge).
        Without an explicit `models.judge` block the judge always uses the
        deterministic default even if it reuses the orchestrator's model.
        """
        if role == "judge" and self.models.judge is None:
            return float(default if default is not None else JUDGE_DEFAULT_TEMPERATURE)
        mc = self.model_for(role)
        if mc.temperature is not None:
            return float(mc.temperature)
        if default is not None:
            return float(default)
        return float(self.sampling.tau)


def load_config(path: str | Path, *, deploy: str | Path | None = None) -> LabelingConfig:
    """Load a YAML config and optionally merge a deploy-only overlay.

    String values may use ${VAR} or ${VAR:-default}.  The overlay is deep-merged
    onto the base config (dicts recursively, lists replaced) so operational
    settings can be swapped without editing the scientific config.
    """
    def load_mapping(config_path: str | Path, *, label: str) -> dict[str, Any]:
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError(f"{label} root must be a mapping")
        return _expand_env(raw)

    raw = load_mapping(path, label="config")
    if deploy is not None:
        overlay = load_mapping(deploy, label="deploy config")
        raw = _deep_merge(raw, overlay)
    return LabelingConfig.model_validate(raw)


def config_to_dict(config: LabelingConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")


def _split_science_runtime(config: LabelingConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    full = config_to_dict(config)
    science = copy.deepcopy(full)
    runtime: dict[str, Any] = {}

    runtime["run"] = {}
    for field in _RUNTIME_RUN_FIELDS:
        if field in science.get("run", {}):
            runtime["run"][field] = science["run"].pop(field)

    runtime["llm"] = science.pop("llm")

    runtime["models"] = {}
    for role in ("default", *MODEL_ROLES):
        role_science = science.get("models", {}).get(role)
        role_runtime: dict[str, Any] = {}
        if isinstance(role_science, dict):
            for field in _RUNTIME_MODEL_FIELDS:
                if field in role_science:
                    role_runtime[field] = role_science.pop(field)
        if role_runtime:
            runtime["models"][role] = role_runtime

    runtime["tokenizer"] = {}
    for field in _RUNTIME_TOKENIZER_FIELDS:
        if field in science.get("tokenizer", {}):
            runtime["tokenizer"][field] = science["tokenizer"].pop(field)

    runtime["tools"] = {}
    for field in _RUNTIME_TOOLS_FIELDS:
        if field in science.get("tools", {}):
            runtime["tools"][field] = science["tools"].pop(field)

    runtime["data"] = {}
    for field in _RUNTIME_DATA_FIELDS:
        if field in science.get("data", {}):
            runtime["data"][field] = science["data"].pop(field)

    runtime["storage"] = science.pop("storage")

    if not runtime["run"]:
        runtime.pop("run")
    if not runtime["models"]:
        runtime.pop("models")
    if not runtime["tokenizer"]:
        runtime.pop("tokenizer")
    if not runtime["tools"]:
        runtime.pop("tools")
    if not runtime["data"]:
        runtime.pop("data")
    return science, runtime


def science_config_to_dict(config: LabelingConfig) -> dict[str, Any]:
    science, _runtime = _split_science_runtime(config)
    return science


def runtime_config_to_dict(config: LabelingConfig) -> dict[str, Any]:
    _science, runtime = _split_science_runtime(config)
    return runtime


def config_hash(config: LabelingConfig) -> str:
    """Scientific config hash (kept as the manifest `config_hash` alias)."""
    from .utils import sha256_json

    return sha256_json(science_config_to_dict(config))


def science_hash(config: LabelingConfig) -> str:
    return config_hash(config)


def runtime_hash(config: LabelingConfig) -> str:
    from .utils import sha256_json

    return sha256_json(runtime_config_to_dict(config))


def runtime_config_diff(old: dict[str, Any], new: dict[str, Any], *, prefix: str = "") -> list[str]:
    """Leaf paths whose runtime values changed (for the resume audit event)."""
    changed: list[str] = []
    keys = sorted(set(old) | set(new))
    for key in keys:
        if key not in old or key not in new:
            changed.append(f"{prefix}{key}")
            continue
        old_value, new_value = old[key], new[key]
        if isinstance(old_value, dict) and isinstance(new_value, dict):
            changed.extend(runtime_config_diff(old_value, new_value, prefix=f"{prefix}{key}."))
        elif old_value != new_value:
            changed.append(f"{prefix}{key}")
    return changed
