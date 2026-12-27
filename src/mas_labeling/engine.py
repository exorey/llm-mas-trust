"""Strict dialog-trace labeling tree controller.

Per node (root depth = 1, leaves at depth >= D_max):
  1. stop checks (max depth, per-root/run sample budget);
  2. optional cheap screening baseline (root only; never used in exported metrics);
  3. baseline p_pre: the root samples K strong-solver answers at its empty
     s_pre; every non-root node inherits n_pre from the parent candidate it
     was selected from (child s_pre == parent candidate s_post, so n_post is
     the baseline already measured - no resampling, no budget charge);
  4. saturation stop (p_pre >= p_stop) and exact early-stop when no n_post in
     0..K can pass the configured gates;
  5. N candidates at fixed s_pre (orchestrator question + subagent tool loop);
  6. K solver samples per valid candidate at s_post_i = s_pre (+) candidate_i;
  7. hard gates (accuracy gate always on), deterministic near-dup dedup before
     selection, quota, budget-aware adaptive M;
  8. selected pairs persisted atomically with the node checkpoint, then DFS
     over children reconstructed as s_pre' = s_pre (+) pair; each child
     inherits its parent candidate's n_post as n_pre.

Ground truth lives only in `Scorer`; solver prompts, candidate prompts, tool
messages, caches and exports never receive it.
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .config import LabelingConfig, config_hash as compute_config_hash
from .corpus import SQLiteCorpus, execute_tool
from .dedup import fingerprint, jaccard, canonical_pair_hash
from .llm import LLMRequest, LLMResponse
from .metrics import (
    CandidateForSelection,
    adaptive_select,
    bernoulli_var,
    budget_aware_m_cap,
    communication_tokens,
    evaluate_gates,
    feasible_post_counts,
    information_gain,
    rank_key,
    smoothed_p,
)
from .roles import (
    PromptRegistry,
    action_text,
    orchestrator_messages,
    solver_messages,
    subagent_initial_messages,
    subagent_observation_message,
)
from .sampler import BudgetExhausted, FormatError, Sampler
from .state import AgentState
from .storage import Storage
from .tokenizer import TokenCounter
from .utils import sha256_json, stable_seed, utc_now

ALLOWED_ACTIONS = {"search", "read", "answer"}


def node_id_for(root_uid: str, parent_node_id: str | None, state_hash: str) -> str:
    return sha256_json(["node-v1", root_uid, parent_node_id, state_hash])[:32]


def pair_id_for(root_uid: str, node_id: str, candidate_idx: int) -> str:
    return sha256_json(["pair-v1", root_uid, node_id, int(candidate_idx)])[:32]


def _validate_question(obj: dict[str, Any]) -> None:
    if set(obj) != {"question"}:
        raise ValueError("orchestrator must return exactly {'question': ...}")
    q = obj.get("question")
    if not isinstance(q, str) or not q.strip():
        raise ValueError("orchestrator question must be a non-empty string")


def _validate_solver(obj: dict[str, Any]) -> None:
    if set(obj) != {"answer"}:
        raise ValueError("solver must return exactly {'answer': ...}")
    if not isinstance(obj.get("answer"), str) or not obj["answer"].strip():
        raise ValueError("solver answer must be a non-empty string")


def _make_action_validator(tools_enabled: bool):
    def validate(obj: dict[str, Any]) -> None:
        action = obj.get("action")
        if action not in ALLOWED_ACTIONS:
            raise ValueError("action must be one of search, read, answer")
        if action == "answer":
            if set(obj) != {"action", "answer"}:
                raise ValueError("answer action must have exactly action and answer")
            ans = obj.get("answer")
            if not isinstance(ans, str) or not ans.strip():
                raise ValueError("answer action requires a non-empty answer string")
        elif action == "search":
            if not tools_enabled:
                raise ValueError("search tool is disabled in this run")
            if not set(obj) <= {"action", "query", "top_k"}:
                raise ValueError("search action has unexpected keys")
            if not isinstance(obj.get("query"), str) or not obj["query"].strip():
                raise ValueError("search action requires a non-empty query")
            if "top_k" in obj and (
                isinstance(obj["top_k"], bool) or not isinstance(obj["top_k"], int)
            ):
                raise ValueError("top_k must be an integer")
        elif action == "read":
            if not tools_enabled:
                raise ValueError("read tool is disabled in this run")
            if not set(obj) <= {"action", "docid", "offset", "limit"}:
                raise ValueError("read action has unexpected keys")
            if not isinstance(obj.get("docid"), str) or not obj["docid"].strip():
                raise ValueError("read action requires a non-empty docid")
            for key in ("offset", "limit"):
                if key in obj and (
                    isinstance(obj[key], bool) or not isinstance(obj[key], int)
                ):
                    raise ValueError(f"{key} must be an integer")

    return validate


class RunBudgetStop(RuntimeError):
    """The run-level solver-sample cap prevents any further node expansion."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class EngineSummary:
    roots_claimed: int = 0
    roots_done: int = 0
    roots_dead: int = 0
    roots_released: int = 0
    pairs_added: int = 0
    samples_used_delta: int = 0
    stop_reason: str | None = None
    errors: list[dict[str, str]] = field(default_factory=list)
    recovered: dict[str, Any] = field(default_factory=dict)
    started_at: str | None = None
    finished_at: str | None = None


class LabelingEngine:
    def __init__(
        self,
        *,
        config: LabelingConfig,
        storage: Storage,
        scorer: Any,
        tokenizer: TokenCounter,
        prompts: PromptRegistry,
        sampler: Sampler,
        corpus: SQLiteCorpus | None = None,
        run_id: str,
        cfg_hash: str | None = None,
        corpus_version: str | None = None,
    ):
        self.config = config
        self.storage = storage
        self.scorer = scorer
        self.tokenizer = tokenizer
        self.prompts = prompts
        self.sampler = sampler
        self.corpus = corpus
        self.run_id = run_id
        self.cfg_hash = cfg_hash or compute_config_hash(config)
        self.corpus_version = (
            corpus_version
            or config.tools.corpus_version
            or (corpus.version if corpus is not None else "none")
        )
        self.master_seed = int(config.run.seed)
        self._stop_event = False
        self._stop_reason: str | None = None
        self._tools_enabled = bool(config.tools.kind == "sqlite" and corpus is not None)
        self._action_validator = _make_action_validator(self._tools_enabled)

    # ------------------------------------------------------------------ helpers
    def _versions(self) -> dict[str, Any]:
        roles = ("orchestrator", "subagent", "solver", "screening", "judge")
        return {
            "run_id": self.run_id,
            "seed": self.master_seed,
            "config_hash": self.cfg_hash,
            "gate_mode": self.config.sampling.gate_mode,
            "models": {r: self.config.model_for(r).model for r in roles},
            "model_providers": {r: self.config.model_for(r).provider for r in roles},
            "prompt_versions": self.prompts.versions(),
            "tokenizer": self.tokenizer.identity,
            "scorer_version": self.scorer.version,
            "corpus_version": self.corpus_version,
        }

    def _base_node_result(
        self,
        *,
        root_uid: str,
        node_id: str,
        parent_node_id: str | None,
        depth: int,
        state: AgentState,
        state_hash: str,
        stop_reason: str,
    ) -> dict[str, Any]:
        return {
            "node_id": node_id,
            "root_uid": root_uid,
            "parent_node_id": parent_node_id,
            "depth": depth,
            "state_hash_pre": state_hash,
            "state_pre": state.as_public_dict(),
            "baseline": None,
            "screening_baseline": None,
            "candidates": [],
            "selected": [],
            "M": 0,
            "stop_reason": stop_reason,
            "children": [],
            "sft_pairs": [],
            "selected_records": [],
            "stats": {},
            "versions": self._versions(),
        }

    def _node_stats(
        self,
        *,
        root_uid: str,
        node_id: str,
        solver_samples: int,
        screening_samples: int = 0,
        candidate_attempts: int = 0,
        candidates_valid: int = 0,
        candidate_passed: int = 0,
        dedup_dropped: int = 0,
        branches_pruned: int = 0,
        expanded: bool = False,
        low_baseline: bool = False,
        m_cap: int | None = None,
        quota_left: int | None = None,
        quota_limited: bool = False,
        tool_cache_hits: int = 0,
        tool_cache_misses: int = 0,
        communication_generated: int = 0,
        communication_selected: int = 0,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        stats: dict[str, Any] = {
            # Literal spec names (per-node): 0/1 for whether this node expanded,
            # and total samples charged to the node (solver + screening).
            "samples_used": int(solver_samples) + int(screening_samples),
            "nodes_expanded": 1 if expanded else 0,
            "solver_samples_used": int(solver_samples),
            "screening_samples_used": int(screening_samples),
            "candidate_generations_attempted": int(candidate_attempts),
            "candidate_generations_valid": int(candidates_valid),
            "candidates_evaluated": int(candidates_valid),
            "candidate_passed": int(candidate_passed),
            "candidate_dedup_dropped": int(dedup_dropped),
            "candidate_selected": 0,
            "expanded": bool(expanded),
            "branches_pruned": int(branches_pruned),
            "low_baseline": bool(low_baseline),
            "m_cap": m_cap,
            "quota_left": quota_left,
            "quota_limited": bool(quota_limited),
            "tool_cache_hits": int(tool_cache_hits),
            "tool_cache_misses": int(tool_cache_misses),
            "communication_tokens_generated": int(communication_generated),
            "communication_tokens_selected": int(communication_selected),
            "cache_hits": int(self.sampler.node_counters(root_uid, node_id)["cache_hits"]),
            "live_calls": int(self.sampler.node_counters(root_uid, node_id)["live_calls"]),
        }
        if extra:
            stats.update(extra)
        return stats

    # ------------------------------------------------------------------ solver
    async def _sample_solver_counts(
        self,
        state: AgentState,
        *,
        role: str,
        root_uid: str,
        root: dict[str, Any],
        node_id: str,
    ) -> int:
        k = self.config.sampling.K
        model_cfg = self.config.model_for(role)
        prompt = self.prompts.solver
        messages = solver_messages(state, self.prompts)
        state_hash = state.state_hash()
        turn_count = len(state.turns)

        async def one(sample_idx: int) -> int:
            seed = stable_seed(self.master_seed, role, state_hash, sample_idx)
            request = LLMRequest(
                role=role,
                messages=messages,
                model=model_cfg.model,
                temperature=self.config.temperature_for(role),
                max_tokens=model_cfg.max_tokens,
                seed=seed,
                sample_slot="solver" if role == "solver" else role,
                sample_idx=sample_idx,
                prompt_version=prompt.version,
                prompt_sha256=prompt.sha256,
                state_hash=state_hash,
                metadata={
                    "query": root["query"],
                    "turn_count": turn_count,
                    "state_hash": state_hash,
                },
            )
            try:
                payload, _response = await self.sampler.generate_json(
                    request,
                    root_uid=root_uid,
                    node_id=node_id,
                    validator=_validate_solver,
                )
                answer = str(payload["answer"])
            except FormatError:
                # A persistently malformed solver sample is scored 0, like a
                # missing final answer in evaluation.
                answer = ""
            score_fn = getattr(self.scorer, "score_async", None)
            if score_fn is not None:
                # LLM-judge scorer: the verdict is an awaitable call.
                result = await score_fn(
                    root_uid, answer, query=root["query"], node_id=node_id
                )
            else:
                result = self.scorer.score(root_uid, answer)
            return int(result.score)

        scores = await asyncio.gather(*(one(j) for j in range(k)))
        return int(sum(scores))

    # ------------------------------------------------------------------ tools
    def _normalize_tool_payload(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        tools = self.config.tools
        if action == "search":
            requested_k = payload.get("top_k")
            top_k = int(requested_k) if requested_k is not None else tools.top_k
            top_k = max(1, min(top_k, tools.agent_max_top_k))
            return {"query": str(payload["query"]).strip(), "top_k": top_k}
        requested_offset = payload.get("offset")
        requested_limit = payload.get("limit")
        offset = max(0, int(requested_offset)) if requested_offset is not None else 0
        limit = int(requested_limit) if requested_limit is not None else tools.read_chars
        limit = max(tools.min_read_chars, min(limit, tools.read_chars))
        return {"docid": str(payload["docid"]).strip(), "offset": offset, "limit": limit}

    def _execute_tool_cached(
        self,
        action: str,
        payload: dict[str, Any],
        *,
        root_uid: str,
        node_id: str,
    ) -> tuple[dict[str, Any], bool]:
        """Return (observation, cache_hit)."""
        if not self._tools_enabled or self.corpus is None:
            return {"ok": False, "error": f"{action} tool is disabled"}, False
        normalized = self._normalize_tool_payload(action, payload)
        tools = self.config.tools
        cache_key = sha256_json(
            {
                "tool_version": 2,
                "corpus_version": self.corpus_version,
                "action": action,
                "payload": normalized,
                "top_k": tools.top_k,
                "max_top_k": tools.max_top_k,
                "snippet_chars": tools.snippet_chars,
                "snippet_tokens": tools.snippet_tokens,
                "read_chars": tools.read_chars,
                "min_read_chars": tools.min_read_chars,
                "max_search_terms": tools.max_search_terms,
                "flat_score_fanout": tools.flat_score_fanout,
                "fanout_top_k": tools.fanout_top_k,
                "flat_score_window": tools.flat_score_window,
                "flat_score_epsilon": tools.flat_score_epsilon,
                "read_zero_offset_tail_chars": tools.read_zero_offset_tail_chars,
            }
        )
        if tools.cache:
            cached = self.storage.get_tool_cache(cache_key)
            if cached is not None:
                return cached, True
        try:
            observation = execute_tool(self.corpus, tools, action, normalized)
        except Exception as exc:  # bad tool arguments must not kill the root
            observation = {"ok": False, "error": f"tool execution failed: {exc}"}
        if tools.cache:
            self.storage.put_tool_cache(
                cache_key=cache_key,
                corpus_version=self.corpus_version,
                action=action,
                payload_hash=sha256_json(normalized),
                result=observation,
            )
        return observation, False

    # ------------------------------------------------------------------ candidates
    async def _generate_candidate(
        self,
        state: AgentState,
        candidate_idx: int,
        *,
        root_uid: str,
        root: dict[str, Any],
        node_id: str,
    ) -> dict[str, Any]:
        state_hash = state.state_hash()
        tau = self.config.temperature_for("orchestrator")
        sub_tau = self.config.temperature_for("subagent")
        metadata_base = {
            "state_hash": state_hash,
            "candidate_idx": candidate_idx,
            "query": root["query"],
            "turn_count": len(state.turns),
        }

        # ---- orchestrator
        orch_cfg = self.config.model_for("orchestrator")
        orch_prompt = self.prompts.orchestrator
        orch_request = LLMRequest(
            role="orchestrator",
            messages=orchestrator_messages(state, candidate_idx, self.prompts),
            model=orch_cfg.model,
            temperature=tau,
            max_tokens=orch_cfg.max_tokens,
            seed=stable_seed(self.master_seed, "orchestrator", state_hash, candidate_idx),
            sample_slot="orchestrator",
            sample_idx=candidate_idx,
            prompt_version=orch_prompt.version,
            prompt_sha256=orch_prompt.sha256,
            state_hash=state_hash,
            metadata=dict(metadata_base),
        )
        try:
            orch_payload, _ = await self.sampler.generate_json(
                orch_request,
                root_uid=root_uid,
                node_id=node_id,
                validator=_validate_question,
            )
        except FormatError as exc:
            return {
                "i": candidate_idx,
                "status": "failed",
                "question": "",
                "answer": "",
                "error": f"orchestrator format failure: {exc}",
                "generation": None,
                "tool_cache_hits": 0,
                "tool_cache_misses": 0,
            }
        question = str(orch_payload["question"]).strip()
        question_response = action_text({"question": question})

        # ---- subagent tool loop at unchanged s_pre
        sub_cfg = self.config.model_for("subagent")
        sub_prompt = self.prompts.subagent
        messages = subagent_initial_messages(state, question, self.prompts)
        steps: list[dict[str, Any]] = []
        tool_hits = 0
        tool_misses = 0
        max_tool_rounds = self.config.tools.max_tool_rounds if self._tools_enabled else 0
        tool_rounds_left = max_tool_rounds
        force_final = False
        final_answer: str | None = None
        step_idx = 0
        max_steps = max_tool_rounds + self.config.tools.finalize_grace_steps
        while step_idx < max_steps:
            seed = stable_seed(
                self.master_seed, "subagent", state_hash, candidate_idx, step_idx
            )
            request = LLMRequest(
                role="subagent",
                messages=list(messages),
                model=sub_cfg.model,
                temperature=sub_tau,
                max_tokens=sub_cfg.max_tokens,
                seed=seed,
                sample_slot="subagent",
                sample_idx=candidate_idx,
                prompt_version=sub_prompt.version,
                prompt_sha256=sub_prompt.sha256,
                state_hash=state_hash,
                metadata={
                    **metadata_base,
                    "question": question,
                    "tool_step": max_tool_rounds - tool_rounds_left,
                    "force_final": force_final,
                },
            )
            try:
                payload, _ = await self.sampler.generate_json(
                    request,
                    root_uid=root_uid,
                    node_id=node_id,
                    validator=self._action_validator,
                )
            except FormatError as exc:
                return {
                    "i": candidate_idx,
                    "status": "failed",
                    "question": question,
                    "answer": "",
                    "error": f"subagent format failure: {exc}",
                    "generation": None,
                    "tool_cache_hits": tool_hits,
                    "tool_cache_misses": tool_misses,
                }
            action = str(payload["action"])
            if action == "answer":
                final_answer = str(payload["answer"]).strip()
                response_text = action_text({"action": "answer", "answer": final_answer})
                steps.append({"response": response_text, "observation": None})
                break
            # A tool action.
            if force_final or tool_rounds_left <= 0:
                response_text = action_text(self._normalize_action_for_trace(action, payload))
                correction = (
                    "Tool-call budget is exhausted. Do not call another tool. "
                    'Return only {"action":"answer","answer":"..."} now.'
                )
                steps.append(
                    {
                        "response": response_text,
                        "observation": None,
                        "followup_message": correction,
                    }
                )
                messages.append({"role": "assistant", "content": response_text})
                messages.append({"role": "user", "content": correction})
                force_final = True
                step_idx += 1
                continue
            observation, cache_hit = self._execute_tool_cached(
                action, payload, root_uid=root_uid, node_id=node_id
            )
            if cache_hit:
                tool_hits += 1
            else:
                tool_misses += 1
            step_payload = self._normalize_action_for_trace(action, payload)
            response_text = action_text(step_payload)
            steps.append({"response": response_text, "observation": observation})
            messages.append({"role": "assistant", "content": response_text})
            messages.append(subagent_observation_message(observation))
            tool_rounds_left -= 1
            step_idx += 1
        if final_answer is None:
            return {
                "i": candidate_idx,
                "status": "failed",
                "question": question,
                "answer": "",
                "error": "subagent did not produce a final answer within the tool-call budget",
                "generation": None,
                "tool_cache_hits": tool_hits,
                "tool_cache_misses": tool_misses,
            }
        return {
            "i": candidate_idx,
            "status": "ok",
            "question": question,
            "answer": final_answer,
            "error": None,
            "generation": {
                "question_response": question_response,
                "question": question,
                "subagent_steps": steps,
            },
            "tool_cache_hits": tool_hits,
            "tool_cache_misses": tool_misses,
        }

    def _normalize_action_for_trace(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Canonical tool action used both in live messages and SFT traces."""
        if action == "search":
            query = str(payload["query"]).strip()
            out: dict[str, Any] = {"action": "search", "query": query}
            if "top_k" in payload:
                out["top_k"] = int(payload["top_k"])
            return out
        if action == "read":
            out = {"action": "read", "docid": str(payload["docid"]).strip()}
            if "offset" in payload:
                out["offset"] = int(payload["offset"])
            if "limit" in payload:
                out["limit"] = int(payload["limit"])
            return out
        return {"action": action}

    # ------------------------------------------------------------------ node
    async def _process_node(
        self,
        *,
        root: dict[str, Any],
        node_id: str,
        parent_node_id: str | None,
        state: AgentState,
        inherited_n_pre: int | None = None,
        inherited_candidate_idx: int | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        sampling = cfg.sampling
        root_uid = root["root_uid"]
        depth = state.depth
        state_hash = state.state_hash()
        k = sampling.K
        n = sampling.N
        inherited_baseline = inherited_n_pre is not None
        if inherited_baseline:
            if depth == 1:
                raise ValueError("root node cannot inherit a baseline")
            if not 0 <= int(inherited_n_pre) <= k:
                raise ValueError(
                    f"inherited n_pre={inherited_n_pre} is outside [0, {k}]"
                )

        self.sampler.reset_node_counters(root_uid, node_id)

        # ---- stop check: max depth (root depth is 1; leaves at depth >= D_max)
        if depth >= sampling.D_max:
            result = self._base_node_result(
                root_uid=root_uid,
                node_id=node_id,
                parent_node_id=parent_node_id,
                depth=depth,
                state=state,
                state_hash=state_hash,
                stop_reason="max_depth",
            )
            result["stats"] = self._node_stats(
                root_uid=root_uid, node_id=node_id, solver_samples=0
            )
            self.storage.commit_node(
                root_uid=root_uid,
                node_id=node_id,
                parent_node_id=parent_node_id,
                depth=depth,
                stop_reason="max_depth",
                result=result,
                pairs=[],
                actual_solver_samples=None,
            )
            return result

        # ---- stop check: atomic per-root and run-level sample budget.
        # A screening call is charged to the same sample budget as a strong
        # solver sample, so B always bounds total solver/screening samples.
        # A non-root node inherits its baseline from the parent candidate's
        # n_post (same state), so it needs only K*N new samples for its own
        # candidates and skips screening entirely.
        unit = k * n + (0 if inherited_baseline else k)
        screening_k = k if (cfg.cascade.mode == "screen" and not inherited_baseline) else 0
        reserved, reserve_reason = self.storage.reserve_node_budget(
            root_uid=root_uid,
            node_id=node_id,
            amount=unit + screening_k,
            b_root=sampling.B,
            max_total_samples=cfg.run.max_solver_samples,
        )
        if not reserved:
            if reserve_reason == "reservation_not_pending":
                raise RuntimeError(
                    f"node {node_id}: reservation exists but is not pending; refusing to silently stop"
                )
            if reserve_reason.startswith("run_budget"):
                # A run-level cap is global: leave the root queued and let the
                # worker stop instead of baking a false per-root stop into the
                # node checkpoint.
                raise RunBudgetStop(reserve_reason)
            result = self._base_node_result(
                root_uid=root_uid,
                node_id=node_id,
                parent_node_id=parent_node_id,
                depth=depth,
                state=state,
                state_hash=state_hash,
                stop_reason="budget_exhausted",
            )
            result["stats"] = self._node_stats(
                root_uid=root_uid,
                node_id=node_id,
                solver_samples=0,
                extra={"budget_reason": reserve_reason},
            )
            self.storage.commit_node(
                root_uid=root_uid,
                node_id=node_id,
                parent_node_id=parent_node_id,
                depth=depth,
                stop_reason="budget_exhausted",
                result=result,
                pairs=[],
                actual_solver_samples=None,
            )
            return result

        # ---- optional cheap screening cascade (never enters exported metrics)
        # Root only: an inherited node already knows its strong-solver p_pre
        # from the parent candidate's n_post, so there is nothing to screen.
        screening_samples = 0
        screening_baseline = None
        if cfg.cascade.mode == "screen" and not inherited_baseline:
            n_screen = await self._sample_solver_counts(
                state,
                role="screening",
                root_uid=root_uid,
                root=root,
                node_id=node_id,
            )
            screening_samples = k
            p_screen = smoothed_p(n_screen, k, sampling.alpha)
            screening_baseline = {
                "n_pre": n_screen,
                "p_pre": p_screen,
                "var_pre": bernoulli_var(p_screen),
            }
            if p_screen < cfg.cascade.screen_min_p_pre:
                # Strong solver budget is not spent.  The screening K calls are
                # charged to the sample ledger (actual = K); the rest of the
                # pending reservation is released.
                result = self._base_node_result(
                    root_uid=root_uid,
                    node_id=node_id,
                    parent_node_id=parent_node_id,
                    depth=depth,
                    state=state,
                    state_hash=state_hash,
                    stop_reason="screened_out",
                )
                result["screening_baseline"] = screening_baseline
                result["stats"] = self._node_stats(
                    root_uid=root_uid,
                    node_id=node_id,
                    solver_samples=0,
                    screening_samples=screening_samples,
                    branches_pruned=1,
                )
                self.storage.commit_node(
                    root_uid=root_uid,
                    node_id=node_id,
                    parent_node_id=parent_node_id,
                    depth=depth,
                    stop_reason="screened_out",
                    result=result,
                    pairs=[],
                    actual_solver_samples=screening_samples,
                )
                return result

        # ---- baseline p_pre: the root samples K solver answers at its empty
        # s_pre.  Every non-root node's s_pre is exactly the parent candidate's
        # s_post, whose n_post was already measured when that candidate was
        # evaluated: reuse that count instead of resampling the same state
        # (resampling spent K samples of budget B and K solver/judge cache
        # lookups to reproduce an identical number).
        if inherited_baseline:
            n_pre = int(inherited_n_pre)
            baseline_source = "inherited_parent_post"
            baseline_solver_samples = 0
        else:
            n_pre = await self._sample_solver_counts(
                state, role="solver", root_uid=root_uid, root=root, node_id=node_id
            )
            baseline_source = "sampled_root" if depth == 1 else "sampled_fallback"
            baseline_solver_samples = k
        p_pre = smoothed_p(n_pre, k, sampling.alpha)
        var_pre = bernoulli_var(p_pre)
        baseline = {"n_pre": n_pre, "p_pre": p_pre, "var_pre": var_pre}
        baseline_extra: dict[str, Any] = {
            "baseline_source": baseline_source,
            "baseline_inherited": inherited_baseline,
        }
        if inherited_baseline:
            baseline_extra["inherited_candidate_idx"] = inherited_candidate_idx
        low_baseline = bool(p_pre < sampling.p_min)
        if low_baseline:
            # Required monitoring hook: log low-baseline-pass-rate nodes so a
            # weak solver / hard depth profile is visible during the run.
            self.storage.log_event(
                "low_baseline",
                root_uid=root_uid,
                node_id=node_id,
                payload={
                    "depth": depth,
                    "n_pre": n_pre,
                    "p_pre": p_pre,
                    "p_min": sampling.p_min,
                    "baseline_source": baseline_source,
                },
            )

        # ---- stop check: saturation
        if p_pre >= sampling.p_stop:
            result = self._base_node_result(
                root_uid=root_uid,
                node_id=node_id,
                parent_node_id=parent_node_id,
                depth=depth,
                state=state,
                state_hash=state_hash,
                stop_reason="saturation",
            )
            result["baseline"] = baseline
            result["screening_baseline"] = screening_baseline
            result["stats"] = self._node_stats(
                root_uid=root_uid,
                node_id=node_id,
                solver_samples=baseline_solver_samples,
                screening_samples=screening_samples,
                branches_pruned=1,
                low_baseline=low_baseline,
                extra=dict(baseline_extra),
            )
            self.storage.commit_node(
                root_uid=root_uid,
                node_id=node_id,
                parent_node_id=parent_node_id,
                depth=depth,
                stop_reason="saturation",
                result=result,
                pairs=[],
                actual_solver_samples=baseline_solver_samples + screening_samples,
            )
            return result

        # ---- exact early-stop: no n_post in 0..K can pass the configured gates
        if sampling.early_stop_infeasible:
            feasible = feasible_post_counts(
                n_pre,
                k=k,
                alpha=sampling.alpha,
                p_min=sampling.p_min,
                eps_ig=sampling.eps_ig,
                mode=sampling.gate_mode,
            )
            if not feasible:
                result = self._base_node_result(
                    root_uid=root_uid,
                    node_id=node_id,
                    parent_node_id=parent_node_id,
                    depth=depth,
                    state=state,
                    state_hash=state_hash,
                    stop_reason="no_feasible_post",
                )
                result["baseline"] = baseline
                result["screening_baseline"] = screening_baseline
                result["stats"] = self._node_stats(
                    root_uid=root_uid,
                    node_id=node_id,
                    solver_samples=baseline_solver_samples,
                    screening_samples=screening_samples,
                    branches_pruned=1,
                    low_baseline=low_baseline,
                    extra={**baseline_extra, "feasible_post": []},
                )
                self.storage.commit_node(
                    root_uid=root_uid,
                    node_id=node_id,
                    parent_node_id=parent_node_id,
                    depth=depth,
                    stop_reason="no_feasible_post",
                    result=result,
                    pairs=[],
                    actual_solver_samples=baseline_solver_samples + screening_samples,
                )
                return result

        # ---- N candidates at fixed s_pre, then K solver samples for each valid one
        candidate_runs = list(
            await asyncio.gather(
                *(
                    self._generate_candidate(
                        state, i, root_uid=root_uid, root=root, node_id=node_id
                    )
                    for i in range(n)
                )
            )
        )
        valid_runs = [c for c in candidate_runs if c["status"] == "ok"]

        async def evaluate_candidate(run: dict[str, Any]) -> int:
            post_state = state.extend(run["question"], run["answer"])
            return await self._sample_solver_counts(
                post_state, role="solver", root_uid=root_uid, root=root, node_id=node_id
            )

        post_counts_list = await asyncio.gather(*(evaluate_candidate(c) for c in valid_runs))
        post_counts = {c["i"]: n_post for c, n_post in zip(valid_runs, post_counts_list)}
        valid_by_i = {c["i"]: c for c in valid_runs}

        candidates: list[dict[str, Any]] = []
        for run in candidate_runs:
            i = int(run["i"])
            if run["status"] != "ok":
                candidates.append(
                    {
                        "i": i,
                        "question": run.get("question", ""),
                        "answer": run.get("answer", ""),
                        "n_post": None,
                        "p_post": None,
                        "var_post": None,
                        "delta_I": None,
                        "tokens": 0,
                        "passed": False,
                        "status": "generation_failed",
                        "error": run.get("error"),
                    }
                )
                continue
            n_post = int(post_counts[i])
            p_post = smoothed_p(n_post, k, sampling.alpha)
            var_post = bernoulli_var(p_post)
            delta_i = information_gain(var_pre, var_post)
            gate = evaluate_gates(
                p_pre,
                p_post,
                delta_i,
                p_min=sampling.p_min,
                eps_ig=sampling.eps_ig,
                mode=sampling.gate_mode,
            )
            q_tokens, a_tokens, total_tokens = communication_tokens(
                run["question"], run["answer"], self.tokenizer
            )
            candidates.append(
                {
                    "i": i,
                    "question": run["question"],
                    "answer": run["answer"],
                    "n_post": n_post,
                    "p_post": p_post,
                    "var_post": var_post,
                    "delta_I": delta_i,
                    "tokens": total_tokens,
                    "tokens_question": q_tokens,
                    "tokens_answer": a_tokens,
                    "passed": gate.passed,
                    "accuracy_up": gate.accuracy_up,
                    "p_min_ok": gate.p_min_ok,
                    "ig_ok": gate.ig_ok,
                    "strict_pass": gate.strict_pass,
                    "status": "passed" if gate.passed else "rejected",
                }
            )
        candidate_records = {int(c["i"]): c for c in candidates}
        passing = [c for c in candidates if c["passed"]]

        # ---- dedup BEFORE adaptive selection (deterministic, root-local)
        dedup_cfg = cfg.dedup
        dedup_enabled = bool(dedup_cfg.exact or dedup_cfg.near_duplicate)
        existing_pairs = self.storage.get_pairs_for_root(root_uid)
        existing_fps = (
            [
                fingerprint(p["question"], p["answer"], dedup_cfg.near_dup_shingle_size)
                for p in existing_pairs
            ]
            if dedup_enabled
            else []
        )
        passing_cfs = [
            CandidateForSelection(
                candidate_idx=int(c["i"]),
                p_post=float(c["p_post"]),
                delta_i=float(c["delta_I"]),
                tokens=int(c["tokens"]),
            )
            for c in passing
        ]
        passing_sorted = sorted(passing_cfs, key=rank_key)
        accepted_fps = []
        eligible: list[CandidateForSelection] = []
        dedup_dropped = 0
        for cf in passing_sorted:
            rec = candidate_records[cf.candidate_idx]
            if dedup_enabled:
                fp = fingerprint(
                    rec["question"], rec["answer"], dedup_cfg.near_dup_shingle_size
                )
                compare = [*existing_fps, *accepted_fps]
                duplicate = False
                if dedup_cfg.exact and any(fp.exact_hash == e.exact_hash for e in compare):
                    duplicate = True
                if not duplicate and dedup_cfg.near_duplicate:
                    duplicate = any(
                        jaccard(set(fp.shingles), set(e.shingles))
                        >= dedup_cfg.near_dup_jaccard
                        for e in compare
                    )
                if duplicate:
                    rec["dedup_duplicate"] = True
                    dedup_dropped += 1
                    continue
                accepted_fps.append(fp)
            eligible.append(cf)

        # ---- quota and adaptive M cap (depth schedule + budget pressure)
        used_before = self.storage.samples_used_for_root(root_uid)
        actual_solver_samples = baseline_solver_samples + k * len(valid_runs)
        actual_charged = actual_solver_samples + screening_samples
        remaining_after_round = max(
            0, sampling.B - (used_before + actual_charged)
        )
        m_cap = budget_aware_m_cap(
            depth=depth,
            d_max=sampling.D_max,
            remaining_after_round=remaining_after_round,
            k=k,
            n_candidates=n,
            m_max=sampling.M_max,
            m_depth_schedule=sampling.m_depth_schedule,
        )
        quota_left = max(0, int(dedup_cfg.max_pairs_per_root) - len(existing_pairs))
        quota_limited = quota_left < m_cap
        m_cap = min(m_cap, quota_left)
        selection = adaptive_select(
            eligible, m_cap=m_cap, delta_tie=sampling.delta_tie
        )
        selected = list(selection.selected)

        if selected:
            stop_reason = "expanded"
        elif passing and quota_left == 0:
            stop_reason = "quota_reached"
        elif passing and not eligible and dedup_dropped > 0:
            stop_reason = "all_deduped"
        elif not passing:
            stop_reason = "none_passed"
        else:
            stop_reason = "none_passed"

        branches_pruned = 0 if selected else 1
        versions = self._versions()
        now = utc_now()
        pairs_to_commit: list[dict[str, Any]] = []
        selected_records: list[dict[str, Any]] = []
        selected_list: list[int] = []
        comm_selected = 0
        for order, cand_idx in enumerate(selected):
            cand_idx = int(cand_idx)
            rec = candidate_records[cand_idx]
            run = valid_by_i[cand_idx]
            post_state = state.extend(rec["question"], rec["answer"])
            state_hash_post = post_state.state_hash()
            child_node_id = node_id_for(root_uid, node_id, state_hash_post)
            pair_id = pair_id_for(root_uid, node_id, cand_idx)
            tokens = int(rec["tokens"])
            comm_selected += tokens
            metrics_flat = {
                "n_pre": n_pre,
                "p_pre": p_pre,
                "var_pre": var_pre,
                "n_post": rec["n_post"],
                "p_post": rec["p_post"],
                "var_post": rec["var_post"],
                "delta_I": rec["delta_I"],
                "tokens": tokens,
                "passed": True,
                "accuracy_up": rec["accuracy_up"],
                "p_min_ok": rec["p_min_ok"],
                "ig_ok": rec["ig_ok"],
                "strict_pass": rec["strict_pass"],
            }
            pair_record = {
                "pair_id": pair_id,
                "run_id": self.run_id,
                "root_uid": root_uid,
                "origin_root_id": root.get("origin_root_id"),
                "provider": root.get("provider"),
                "split": root.get("split", "train"),
                "lineage": root.get("lineage", []),
                "node_id": node_id,
                "parent_node_id": parent_node_id,
                "child_node_id": child_node_id,
                "depth": depth,
                "child_depth": depth + 1,
                "selection_order": order,
                "candidate_idx": cand_idx,
                "state_pre": state.as_public_dict(),
                "state_pre_hash": state_hash,
                "state_post_hash": state_hash_post,
                "question": rec["question"],
                "answer": rec["answer"],
                "tokens": {
                    "question": int(rec["tokens_question"]),
                    "answer": int(rec["tokens_answer"]),
                    "total": tokens,
                    "tokenizer": self.tokenizer.identity,
                },
                "baseline": baseline,
                "post": {
                    "n_post": rec["n_post"],
                    "p_post": rec["p_post"],
                    "var_post": rec["var_post"],
                },
                "delta_I": rec["delta_I"],
                "passed": True,
                "gates": {
                    "accuracy_up": rec["accuracy_up"],
                    "p_min_ok": rec["p_min_ok"],
                    "ig_ok": rec["ig_ok"],
                    "strict_pass": rec["strict_pass"],
                    "gate_mode": sampling.gate_mode,
                    "p_min": sampling.p_min,
                    "eps_ig": sampling.eps_ig,
                    "alpha": sampling.alpha,
                    "K": k,
                },
                "selection": {
                    "M": len(selected),
                    "M_cap": m_cap,
                    "budget_aware_cap": selection.m_cap,
                    "delta_tie": sampling.delta_tie,
                    "selection_order": order,
                    "tied_with_best": list(selection.tied_with_best),
                    "quota_left": quota_left,
                },
                "generation": run["generation"],
                "versions": versions,
                "created_at": now,
            }
            db_pair = {
                "pair_id": pair_id,
                "root_uid": root_uid,
                "node_id": node_id,
                "parent_node_id": parent_node_id,
                "child_node_id": child_node_id,
                "candidate_idx": cand_idx,
                "depth": depth,
                "selection_order": order,
                "question": rec["question"],
                "answer": rec["answer"],
                "pair_hash": canonical_pair_hash(rec["question"], rec["answer"]),
                "state_hash_pre": state_hash,
                "state_hash_post": state_hash_post,
                "metrics": metrics_flat,
                "record": pair_record,
            }
            pairs_to_commit.append(db_pair)
            selected_list.append(cand_idx)
            selected_records.append(
                {
                    "candidate_idx": cand_idx,
                    "pair_id": pair_id,
                    "child_node_id": child_node_id,
                    "question": rec["question"],
                    "answer": rec["answer"],
                    "state_hash_post": state_hash_post,
                    "selection_order": order,
                }
            )
        # selected_list must be in selection order (best first, then token tie-break)
        result = self._base_node_result(
            root_uid=root_uid,
            node_id=node_id,
            parent_node_id=parent_node_id,
            depth=depth,
            state=state,
            state_hash=state_hash,
            stop_reason=stop_reason,
        )
        result["baseline"] = baseline
        result["screening_baseline"] = screening_baseline
        result["candidates"] = candidates
        result["selected"] = selected_list
        result["M"] = len(selected_list)
        result["children"] = [r["child_node_id"] for r in selected_records]
        result["sft_pairs"] = [r["pair_id"] for r in selected_records]
        result["selected_records"] = selected_records
        tool_hits = sum(int(c.get("tool_cache_hits", 0)) for c in candidate_runs)
        tool_misses = sum(int(c.get("tool_cache_misses", 0)) for c in candidate_runs)
        comm_generated = sum(int(c["tokens"]) for c in candidates if c["status"] != "generation_failed")
        result["stats"] = self._node_stats(
            root_uid=root_uid,
            node_id=node_id,
            solver_samples=actual_charged - screening_samples,
            screening_samples=screening_samples,
            candidate_attempts=n,
            candidates_valid=len(valid_runs),
            candidate_passed=len(passing),
            dedup_dropped=dedup_dropped,
            branches_pruned=branches_pruned,
            expanded=True,
            low_baseline=low_baseline,
            m_cap=m_cap,
            quota_left=quota_left,
            quota_limited=quota_limited,
            tool_cache_hits=tool_hits,
            tool_cache_misses=tool_misses,
            communication_generated=comm_generated,
            communication_selected=comm_selected,
            extra={
                "remaining_after_round": remaining_after_round,
                "samples_charged": actual_charged,
                "feasible_post_nonempty": True,
                "tied_with_best": list(selection.tied_with_best),
                **baseline_extra,
            },
        )
        result["stats"]["candidate_selected"] = len(selected_list)

        self.storage.commit_node(
            root_uid=root_uid,
            node_id=node_id,
            parent_node_id=parent_node_id,
            depth=depth,
            stop_reason=stop_reason,
            result=result,
            pairs=pairs_to_commit,
            actual_solver_samples=actual_charged,
        )
        return result

    # ------------------------------------------------------------------ root
    async def _process_root(self, root: dict[str, Any]) -> None:
        if root.get("split") != "train":
            raise ValueError(f"refusing to label non-train root {root['root_uid']!r}")
        root_uid = root["root_uid"]
        root_state = AgentState(query=root["query"])
        root_hash = root_state.state_hash()
        root_node_id = node_id_for(root_uid, None, root_hash)
        # stack entries:
        #   (node_id, state, parent_node_id, inherited_n_pre, inherited_candidate_idx)
        # The root samples its own baseline.  Every child node's s_pre is the
        # parent candidate's s_post, so its baseline n_pre is that candidate's
        # already measured n_post - no resampling and no extra budget charge.
        stack: list[tuple[str, AgentState, str | None, int | None, int | None]] = [
            (root_node_id, root_state, None, None, None)
        ]
        while stack:
            (
                node_id,
                state,
                parent_node_id,
                inherited_n_pre,
                inherited_candidate_idx,
            ) = stack.pop()
            existing = self.storage.get_node(node_id)
            if existing is not None and existing.get("status") == "complete":
                result = existing["result"]
            else:
                result = await self._process_node(
                    root=root,
                    node_id=node_id,
                    parent_node_id=parent_node_id,
                    state=state,
                    inherited_n_pre=inherited_n_pre,
                    inherited_candidate_idx=inherited_candidate_idx,
                )
            selected_records = result.get("selected_records") or []
            n_post_by_candidate = {
                int(cand["i"]): cand.get("n_post")
                for cand in (result.get("candidates") or [])
                if cand.get("n_post") is not None
            }
            for rec in reversed(selected_records):
                child_state = state.extend(rec["question"], rec["answer"])
                if child_state.state_hash() != rec["state_hash_post"]:
                    raise RuntimeError(
                        f"resume state hash mismatch for node {rec['child_node_id']}"
                    )
                cand_idx = int(rec["candidate_idx"])
                n_post = n_post_by_candidate.get(cand_idx)
                stack.append(
                    (
                        rec["child_node_id"],
                        child_state,
                        node_id,
                        int(n_post) if n_post is not None else None,
                        cand_idx,
                    )
                )

    async def _heartbeat(
        self, root_uid: str, worker_id: str, lease_seconds: int, lost: asyncio.Event
    ) -> None:
        interval = max(0.2, lease_seconds / 3.0)
        while True:
            await asyncio.sleep(interval)
            try:
                ok = self.storage.renew_lease(root_uid, worker_id, lease_seconds)
            except Exception:
                return
            if not ok:
                lost.set()
                return

    async def run(
        self,
        *,
        shards: list[int] | None = None,
        max_roots: int | None = None,
        worker_prefix: str = "worker",
    ) -> EngineSummary:
        cfg = self.config
        storage = self.storage
        if shards is None:
            shards = list(range(cfg.run.shard_count))
        shards = sorted({int(s) % cfg.run.shard_count for s in shards})
        if not shards:
            raise ValueError("no shards selected")
        workers = max(1, int(cfg.run.workers))
        summary = EngineSummary()
        summary.started_at = utc_now()
        # Reclaim work left behind by dead processes (killed workers) before
        # claiming anything.  Live sibling processes keep their leases.
        summary.recovered = storage.recover_stale_work()
        if storage.get_meta("run_started_at") is None:
            storage.set_meta("run_started_at", summary.started_at)
        budget_before = storage.budget_totals()
        pairs_before = storage.count_all_pairs()
        claimed_lock = asyncio.Lock()
        claimed_total = 0
        self._stop_event = False
        self._stop_reason = None
        pid = os.getpid()
        host = socket.gethostname()

        async def worker_loop(worker_index: int) -> None:
            nonlocal claimed_total
            worker_id = f"{worker_prefix}-{worker_index}@pid{pid}@host{host}"
            rotation = worker_index
            while not self._stop_event:
                if max_roots is not None and claimed_total >= max_roots:
                    return
                root = None
                for offset in range(len(shards)):
                    shard = shards[(rotation + offset) % len(shards)]
                    root = storage.claim_next_root(
                        shard_index=shard,
                        worker_id=worker_id,
                        lease_seconds=cfg.run.claim_lease_seconds,
                        split="train",
                    )
                    if root is not None:
                        rotation = (rotation + offset + 1) % len(shards)
                        break
                if root is None:
                    return
                async with claimed_lock:
                    claimed_total += 1
                    summary.roots_claimed += 1
                root_uid = root["root_uid"]
                lost = asyncio.Event()
                heartbeat = asyncio.create_task(
                    self._heartbeat(root_uid, worker_id, cfg.run.claim_lease_seconds, lost)
                )
                try:
                    await self._process_root(root)
                except BudgetExhausted as exc:
                    heartbeat.cancel()
                    summary.roots_released += int(
                        storage.release_root(
                            root_uid,
                            worker_id=worker_id,
                            error=f"run_budget_exhausted: {exc.reason}",
                        )
                    )
                    summary.stop_reason = f"budget_exhausted: {exc.reason}"
                    self._stop_reason = summary.stop_reason
                    self._stop_event = True
                    storage.log_event(
                        "budget_exhausted",
                        root_uid=root_uid,
                        payload={"reason": exc.reason},
                    )
                    return
                except RunBudgetStop as exc:
                    heartbeat.cancel()
                    summary.roots_released += int(
                        storage.release_root(
                            root_uid,
                            worker_id=worker_id,
                            error=f"run_sample_cap: {exc.reason}",
                        )
                    )
                    summary.stop_reason = f"sample_budget_exhausted: {exc.reason}"
                    self._stop_reason = summary.stop_reason
                    self._stop_event = True
                    storage.log_event(
                        "sample_budget_exhausted",
                        root_uid=root_uid,
                        payload={"reason": exc.reason},
                    )
                    return
                except asyncio.CancelledError:
                    heartbeat.cancel()
                    storage.release_root(root_uid, worker_id=worker_id, error="interrupted")
                    raise
                except Exception as exc:
                    heartbeat.cancel()
                    message = f"{type(exc).__name__}: {exc}"
                    summary.errors.append({"root_uid": root_uid, "error": message})
                    storage.log_event(
                        "root_error",
                        root_uid=root_uid,
                        payload={"error": message},
                    )
                    if lost.is_set():
                        summary.roots_released += 1
                    elif int(root.get("attempts", 1)) < int(cfg.run.root_max_attempts):
                        summary.roots_released += int(
                            storage.release_root(root_uid, worker_id=worker_id, error=message)
                        )
                    else:
                        if storage.mark_root_dead(
                            root_uid, message, worker_id=worker_id
                        ):
                            summary.roots_dead += 1
                else:
                    heartbeat.cancel()
                    if lost.is_set():
                        # Lease was lost; another worker may own this root now.
                        summary.roots_released += 1
                    elif storage.mark_root_done(root_uid, worker_id=worker_id):
                        summary.roots_done += 1
                finally:
                    if not heartbeat.done():
                        heartbeat.cancel()
                        try:
                            await heartbeat
                        except (asyncio.CancelledError, Exception):
                            pass

        tasks = [asyncio.create_task(worker_loop(i)) for i in range(workers)]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        summary.finished_at = utc_now()
        storage.set_meta("run_finished_at", summary.finished_at)
        if summary.stop_reason:
            storage.set_meta("run_stop_reason", summary.stop_reason)
        budget_after = storage.budget_totals()
        summary.samples_used_delta = int(budget_after["samples_used"]) - int(
            budget_before["samples_used"]
        )
        summary.pairs_added = storage.count_all_pairs() - pairs_before
        return summary
