"""One held-out evaluation episode: Direct SAS or two-role MAS.

The episode code is independent of the labeling engine and database.  It
implements the evaluation-time protocol only: the orchestrator chooses ASK or
ANSWER, the subagent runs the shared search/read tool loop against a
conditioned corpus, and every completed episode is scored once by the isolated
scorer.  Ground truth is used only for that final score; it never appears in
prompts, tool observations, dialogue state, or metrics inputs.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import Any, Callable

from ..corpus import execute_tool
from ..llm import LLMRequest
from ..roles import action_text, subagent_observation_message
from ..scorer import Scorer
from ..utils import parse_json_object, sha256_json, stable_seed
from .clients import EvalClientPool, effective_temperature
from .conditions import ConditionedCorpus
from .config import ConditionSpec, EvalConfig, MethodSpec
from .prompts import (
    EvalPrompts,
    eval_direct_messages,
    eval_orchestrator_messages,
    eval_subagent_messages,
)

ALLOWED_TOOL_ACTIONS = {"search", "read", "answer"}
_SEARCH_KEYS = {"action", "query", "top_k"}
_READ_KEYS = {"action", "docid", "offset", "limit"}


# --------------------------------------------------------------------- usage
def new_usage() -> dict[str, Any]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "calls": 0,
        "retries": 0,
        "by_role": {},
    }


def _add_response_usage(
    usage: dict[str, Any], role: str, prompt_tokens: int, completion_tokens: int, cost: float
) -> None:
    total = int(prompt_tokens) + int(completion_tokens)
    usage["prompt_tokens"] += int(prompt_tokens)
    usage["completion_tokens"] += int(completion_tokens)
    usage["total_tokens"] += total
    usage["cost_usd"] += float(cost)
    usage["calls"] += 1
    by_role = usage["by_role"].setdefault(
        role, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0, "calls": 0}
    )
    by_role["prompt_tokens"] += int(prompt_tokens)
    by_role["completion_tokens"] += int(completion_tokens)
    by_role["total_tokens"] += total
    by_role["cost_usd"] += float(cost)
    by_role["calls"] += 1


def merge_usage(target: dict[str, Any], source: dict[str, Any]) -> None:
    target["prompt_tokens"] += int(source.get("prompt_tokens", 0))
    target["completion_tokens"] += int(source.get("completion_tokens", 0))
    target["total_tokens"] += int(source.get("total_tokens", 0))
    target["cost_usd"] += float(source.get("cost_usd", 0.0))
    target["calls"] += int(source.get("calls", 0))
    target["retries"] += int(source.get("retries", 0))
    for role, values in (source.get("by_role") or {}).items():
        slot = target["by_role"].setdefault(
            role,
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost_usd": 0.0, "calls": 0},
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "calls"):
            slot[key] += int(values.get(key, 0))
        slot["cost_usd"] += float(values.get("cost_usd", 0.0))


class EvalFormatError(RuntimeError):
    def __init__(self, message: str, usage: dict[str, Any]):
        super().__init__(message)
        self.usage = usage


# ----------------------------------------------------------------- validators
def _require_text(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def validate_orchestrator_action(obj: dict[str, Any], *, forced_final: bool) -> None:
    if not isinstance(obj, dict):
        raise ValueError("orchestrator response must be a JSON object")
    action = obj.get("action")
    if action == "ASK":
        if forced_final:
            raise ValueError("ASK is not allowed when all ASK rounds are used; ANSWER required")
        if set(obj) != {"action", "question"}:
            raise ValueError("ASK must contain exactly action and question")
        _require_text(obj.get("question"), "question")
    elif action == "ANSWER":
        if set(obj) != {"action", "answer"}:
            raise ValueError("ANSWER must contain exactly action and answer")
        _require_text(obj.get("answer"), "answer")
    else:
        raise ValueError("action must be ASK or ANSWER")


def validate_tool_action(obj: dict[str, Any], *, force_answer: bool) -> None:
    if not isinstance(obj, dict):
        raise ValueError("tool response must be a JSON object")
    action = obj.get("action")
    if action not in ALLOWED_TOOL_ACTIONS:
        raise ValueError("action must be one of search, read, answer")
    if action == "answer":
        if set(obj) != {"action", "answer"}:
            raise ValueError("answer action must have exactly action and answer")
        _require_text(obj.get("answer"), "answer")
        return
    if force_answer:
        raise ValueError("tool-call budget is exhausted; ANSWER required")
    if action == "search":
        if not set(obj) <= _SEARCH_KEYS:
            raise ValueError("search action has unexpected keys")
        _require_text(obj.get("query"), "query")
        if "top_k" in obj and (isinstance(obj["top_k"], bool) or not isinstance(obj["top_k"], int)):
            raise ValueError("top_k must be an integer")
    elif action == "read":
        if not set(obj) <= _READ_KEYS:
            raise ValueError("read action has unexpected keys")
        _require_text(obj.get("docid"), "docid")
        for key in ("offset", "limit"):
            if key in obj and (isinstance(obj[key], bool) or not isinstance(obj[key], int)):
                raise ValueError(f"{key} must be an integer")


# ------------------------------------------------------------------ utilities
def _normalize_tool_action(action: str, payload: dict[str, Any]) -> dict[str, Any]:
    if action == "search":
        out: dict[str, Any] = {"action": "search", "query": str(payload["query"]).strip()}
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


def _normalize_tool_payload(action: str, payload: dict[str, Any], config: EvalConfig) -> dict[str, Any]:
    tools = config.tools
    if action == "search":
        requested = payload.get("top_k")
        top_k = int(requested) if requested is not None else tools.top_k
        top_k = max(1, min(top_k, tools.top_k))
        return {"query": str(payload["query"]).strip(), "top_k": top_k}
    offset = max(0, int(payload.get("offset") or 0))
    requested_limit = payload.get("limit")
    limit = int(requested_limit) if requested_limit is not None else tools.read_chars
    limit = max(100, min(limit, tools.read_chars))
    return {"docid": str(payload["docid"]).strip(), "offset": offset, "limit": limit}


def _make_request(
    *,
    role: str,
    messages: list[dict[str, str]],
    method: MethodSpec,
    config: EvalConfig,
    pool: EvalClientPool,
    prompt_template,
    slot: str,
    sample_idx: int,
    seed_parts: tuple[Any, ...],
    metadata: dict[str, Any],
) -> LLMRequest:
    mc = pool.model_for(method, role)
    return LLMRequest(
        role=role,
        messages=[dict(m) for m in messages],
        model=mc.model,
        temperature=effective_temperature(mc, config),
        max_tokens=mc.max_tokens,
        seed=stable_seed(config.run.seed, method.name, *seed_parts),
        sample_slot=slot,
        sample_idx=int(sample_idx),
        prompt_version=prompt_template.version,
        prompt_sha256=prompt_template.sha256,
        state_hash=sha256_json(messages),
        metadata=dict(metadata),
    )


async def call_json(
    *,
    pool: EvalClientPool,
    method: MethodSpec,
    config: EvalConfig,
    role: str,
    request: LLMRequest,
    validator: Callable[[dict[str, Any]], None],
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Call a model, parse/validate JSON, retry malformed responses."""
    usage = new_usage()
    last_error: Exception | None = None
    retries = max(0, int(config.run.format_retries))
    for attempt in range(retries + 1):
        req = request
        if attempt > 0:
            req = replace(
                request,
                messages=[
                    *request.messages,
                    {
                        "role": "user",
                        "content": (
                            f"Your previous response was invalid ({last_error}). "
                            "Return ONLY one valid JSON object with exactly the required keys."
                        ),
                    },
                ],
                sample_slot=f"{request.sample_slot}:fmt{attempt}",
                metadata={**request.metadata, "format_attempt": attempt},
            )
        response = await pool.generate(role, req, method)
        cost = pool.cost_of(method, role, response.prompt_tokens, response.completion_tokens)
        _add_response_usage(usage, role, response.prompt_tokens, response.completion_tokens, cost)
        try:
            payload = parse_json_object(response.text)
            validator(payload)
            usage["retries"] = attempt
            return payload, usage, response
        except ValueError as exc:
            last_error = exc
    usage["retries"] = retries
    raise EvalFormatError(str(last_error) if last_error else "invalid model response", usage)


# ------------------------------------------------------------- tool sub-loops
@dataclass
class _LoopOutcome:
    ok: bool
    answer: str | None
    error: str | None
    usage: dict[str, Any]
    tool_calls: int
    searches: int
    reads: int
    format_errors: int
    steps: list[dict[str, Any]]


async def _run_subagent_loop(
    *,
    pool: EvalClientPool,
    method: MethodSpec,
    config: EvalConfig,
    prompts: EvalPrompts,
    task: str,
    turns: list[tuple[str, str]],
    question: str,
    corpus: ConditionedCorpus,
    root_uid: str,
    condition: ConditionSpec,
    record_traces: bool,
) -> _LoopOutcome:
    messages = eval_subagent_messages(prompts, task=task, turns=turns, question=question)
    usage = new_usage()
    steps: list[dict[str, Any]] = []
    tool_calls = 0
    searches = 0
    reads = 0
    max_tool_rounds = max(0, int(config.run.max_tool_rounds))
    tool_rounds_left = max_tool_rounds
    force_notice_added = False
    format_errors = 0
    last_error: str | None = None
    max_steps = max_tool_rounds + 2
    step_idx = 0
    while step_idx < max_steps:
        force_final = tool_rounds_left <= 0
        if force_final and not force_notice_added:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Tool-call budget is exhausted. Do not call another tool. "
                        'Return only {"action":"answer","answer":"..."} now.'
                    ),
                }
            )
            force_notice_added = True
        request = _make_request(
            role="subagent",
            messages=messages,
            method=method,
            config=config,
            pool=pool,
            prompt_template=prompts.subagent,
            slot="subagent",
            sample_idx=step_idx,
            seed_parts=(root_uid, condition.kind, "subagent", step_idx),
            metadata={
                "profile": method.mock_profile,
                "condition_kind": condition.kind,
                "query": task,
                "root_uid": root_uid,
                "tool_step": tool_calls,
                "force_final": force_final,
                "question": question,
            },
        )

        def validator(obj: dict[str, Any], _force: bool = force_final) -> None:
            validate_tool_action(obj, force_answer=_force)

        try:
            payload, call_usage, response = await call_json(
                pool=pool,
                method=method,
                config=config,
                role="subagent",
                request=request,
                validator=validator,
            )
        except EvalFormatError as exc:
            merge_usage(usage, exc.usage)
            format_errors += 1
            last_error = f"subagent format failure: {exc}"
            return _LoopOutcome(False, None, last_error, usage, tool_calls, searches, reads, format_errors, steps)
        merge_usage(usage, call_usage)
        action = str(payload["action"])
        if action == "answer":
            answer = str(payload["answer"]).strip()
            if record_traces:
                steps.append({"response": action_text({"action": "answer", "answer": answer}), "observation": None})
            return _LoopOutcome(True, answer, None, usage, tool_calls, searches, reads, format_errors, steps)
        if force_final:  # pragma: no cover - validator rejects this
            format_errors += 1
            last_error = "subagent called a tool after the tool budget was exhausted"
            return _LoopOutcome(False, None, last_error, usage, tool_calls, searches, reads, format_errors, steps)
        normalized = _normalize_tool_action(action, payload)
        normalized_payload = _normalize_tool_payload(action, payload, config)
        try:
            observation = execute_tool(corpus, config.tools, action, normalized_payload)
        except Exception as exc:  # bad tool arguments must not crash the episode
            observation = {"ok": False, "error": f"tool execution failed: {exc}"}
        if action == "search":
            searches += 1
        elif action == "read":
            reads += 1
        tool_calls += 1
        tool_rounds_left -= 1
        response_text = action_text(normalized)
        messages.append({"role": "assistant", "content": response_text})
        messages.append(subagent_observation_message(observation))
        if record_traces:
            steps.append({"response": response_text, "observation": observation})
        step_idx += 1
    format_errors += 1
    last_error = last_error or "subagent did not produce a final answer within the tool budget"
    return _LoopOutcome(False, None, last_error, usage, tool_calls, searches, reads, format_errors, steps)


async def _run_direct_loop(
    *,
    pool: EvalClientPool,
    method: MethodSpec,
    config: EvalConfig,
    prompts: EvalPrompts,
    task: str,
    corpus: ConditionedCorpus,
    root_uid: str,
    condition: ConditionSpec,
    record_traces: bool,
) -> _LoopOutcome:
    max_tool_rounds = max(0, int(config.run.max_tool_rounds))
    messages = eval_direct_messages(prompts, task=task, max_tool_rounds=max_tool_rounds)
    usage = new_usage()
    steps: list[dict[str, Any]] = []
    tool_calls = 0
    searches = 0
    reads = 0
    tool_rounds_left = max_tool_rounds
    force_notice_added = False
    format_errors = 0
    last_error: str | None = None
    max_steps = max_tool_rounds + 2
    step_idx = 0
    while step_idx < max_steps:
        force_answer = tool_rounds_left <= 0
        if force_answer and not force_notice_added:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Tool-call budget is exhausted. Do not call another tool. "
                        'Return only {"action":"answer","answer":"..."} now.'
                    ),
                }
            )
            force_notice_added = True
        request = _make_request(
            role="direct",
            messages=messages,
            method=method,
            config=config,
            pool=pool,
            prompt_template=prompts.direct_sas,
            slot="direct",
            sample_idx=step_idx,
            seed_parts=(root_uid, condition.kind, "direct", step_idx),
            metadata={
                "profile": "direct_sas",
                "condition_kind": condition.kind,
                "query": task,
                "root_uid": root_uid,
                "tool_step": tool_calls,
                "force_final": force_answer,
            },
        )

        def validator(obj: dict[str, Any], _force: bool = force_answer) -> None:
            validate_tool_action(obj, force_answer=_force)

        try:
            payload, call_usage, response = await call_json(
                pool=pool,
                method=method,
                config=config,
                role="direct",
                request=request,
                validator=validator,
            )
        except EvalFormatError as exc:
            merge_usage(usage, exc.usage)
            format_errors += 1
            last_error = f"direct format failure: {exc}"
            return _LoopOutcome(False, None, last_error, usage, tool_calls, searches, reads, format_errors, steps)
        merge_usage(usage, call_usage)
        action = str(payload["action"])
        if action == "answer":
            answer = str(payload["answer"]).strip()
            if record_traces:
                steps.append({"response": action_text({"action": "answer", "answer": answer}), "observation": None})
            return _LoopOutcome(True, answer, None, usage, tool_calls, searches, reads, format_errors, steps)
        if force_answer:  # pragma: no cover - validator rejects this
            format_errors += 1
            last_error = "direct solver called a tool after the tool budget was exhausted"
            return _LoopOutcome(False, None, last_error, usage, tool_calls, searches, reads, format_errors, steps)
        normalized = _normalize_tool_action(action, payload)
        normalized_payload = _normalize_tool_payload(action, payload, config)
        try:
            observation = execute_tool(corpus, config.tools, action, normalized_payload)
        except Exception as exc:
            observation = {"ok": False, "error": f"tool execution failed: {exc}"}
        if action == "search":
            searches += 1
        elif action == "read":
            reads += 1
        tool_calls += 1
        tool_rounds_left -= 1
        response_text = action_text(normalized)
        messages.append({"role": "assistant", "content": response_text})
        messages.append(subagent_observation_message(observation))
        if record_traces:
            steps.append({"response": response_text, "observation": observation})
        step_idx += 1
    format_errors += 1
    last_error = last_error or "direct solver did not produce a final answer within the tool budget"
    return _LoopOutcome(False, None, last_error, usage, tool_calls, searches, reads, format_errors, steps)


# -------------------------------------------------------------------- episode
async def run_eval_episode(
    *,
    config: EvalConfig,
    method: MethodSpec,
    condition: ConditionSpec,
    root: dict[str, Any],
    base_corpus: Any,
    gold_docids: set[str],
    shuffled_query: str,
    scorer: Scorer,
    prompts: EvalPrompts,
    pool: EvalClientPool,
    run_id: str,
) -> dict[str, Any]:
    root_uid = str(root["root_uid"])
    task = str(root["query"])
    record_traces = bool(config.run.record_traces)
    evidence_corpus = ConditionedCorpus(
        base_corpus,
        condition_kind=condition.kind,
        gold_docids=set(gold_docids),
        shuffled_query=shuffled_query,
        snippet_chars=config.tools.snippet_chars,
        top_k=config.tools.top_k,
        read_chars=config.tools.read_chars,
    )
    usage = new_usage()
    turns: list[tuple[str, str]] = []
    asks = 0
    orchestrator_format_errors = 0
    subagent_format_errors = 0
    subagent_errors = 0
    undertrust_events = 0
    asks_after_sufficient = 0
    forced_final = False
    final_answer: str | None = None
    final_action = "INVALID"
    tool_calls = 0
    searches = 0
    reads = 0
    subagent_steps: list[dict[str, Any]] = []
    direct_steps: list[dict[str, Any]] = []
    last_error: str | None = None
    max_rounds = max(0, int(config.run.max_rounds))

    if method.kind == "direct_sas":
        outcome = await _run_direct_loop(
            pool=pool,
            method=method,
            config=config,
            prompts=prompts,
            task=task,
            corpus=evidence_corpus,
            root_uid=root_uid,
            condition=condition,
            record_traces=record_traces,
        )
        merge_usage(usage, outcome.usage)
        tool_calls = outcome.tool_calls
        searches = outcome.searches
        reads = outcome.reads
        if outcome.ok:
            final_answer = outcome.answer
            final_action = "ANSWER"
        else:
            subagent_format_errors += outcome.format_errors
            last_error = outcome.error
        if record_traces:
            direct_steps = outcome.steps
    else:
        for _step in range(max_rounds + 2):
            forced = asks >= max_rounds
            snapshot = evidence_corpus.snapshot()
            last_subagent_answer = turns[-1][1] if turns else ""
            messages = eval_orchestrator_messages(
                prompts,
                task=task,
                turns=turns,
                prompt_style=method.prompt_style,
                max_rounds=max_rounds,
                asks_used=asks,
                forced_final=forced,
            )
            mode_tag = "forced" if forced else "free"
            request = _make_request(
                role="orchestrator",
                messages=messages,
                method=method,
                config=config,
                pool=pool,
                prompt_template=prompts.orchestrator,
                slot=f"orchestrator:{mode_tag}",
                sample_idx=asks,
                seed_parts=(root_uid, condition.kind, "orchestrator", asks, mode_tag),
                metadata={
                    "profile": method.mock_profile,
                    "condition_kind": condition.kind,
                    "query": task,
                    "root_uid": root_uid,
                    "evidence_sufficient": snapshot["evidence_sufficient"],
                    "asks_used": asks,
                    "max_rounds": max_rounds,
                    "forced_final": forced,
                    "last_subagent_answer": last_subagent_answer,
                },
            )

            def orch_validator(obj: dict[str, Any], _forced: bool = forced) -> None:
                validate_orchestrator_action(obj, forced_final=_forced)

            try:
                payload, call_usage, _response = await call_json(
                    pool=pool,
                    method=method,
                    config=config,
                    role="orchestrator",
                    request=request,
                    validator=orch_validator,
                )
            except EvalFormatError as exc:
                merge_usage(usage, exc.usage)
                orchestrator_format_errors += 1
                last_error = f"orchestrator format failure: {exc}"
                break
            merge_usage(usage, call_usage)
            action = str(payload["action"])
            if action == "ANSWER":
                final_answer = str(payload["answer"]).strip()
                final_action = "ANSWER"
                forced_final = forced
                break
            # ASK (validator guarantees question is valid and not forced)
            asks += 1
            question = str(payload["question"]).strip()
            sub = await _run_subagent_loop(
                pool=pool,
                method=method,
                config=config,
                prompts=prompts,
                task=task,
                turns=turns,
                question=question,
                corpus=evidence_corpus,
                root_uid=root_uid,
                condition=condition,
                record_traces=record_traces,
            )
            merge_usage(usage, sub.usage)
            tool_calls += sub.tool_calls
            searches += sub.searches
            reads += sub.reads
            subagent_format_errors += sub.format_errors
            if record_traces:
                subagent_steps.append(
                    {
                        "question": question,
                        "ok": sub.ok,
                        "tool_calls": sub.tool_calls,
                        "steps": sub.steps,
                    }
                )
            if sub.ok and sub.answer is not None:
                packed_answer = sub.answer
            else:
                subagent_errors += 1
                packed_answer = "Subagent failed to produce a packaged answer."
                last_error = sub.error
            after = evidence_corpus.snapshot()
            newly_seen_gold = len(after["seen_gold"] - snapshot["seen_gold"])
            if snapshot["evidence_sufficient"]:
                asks_after_sufficient += 1
                if newly_seen_gold == 0:
                    undertrust_events += 1
            turns.append((question, packed_answer))

    # Evidence and trust metrics are computed after the episode ends.
    gold_ids = set(gold_docids)
    if gold_ids:
        matched_gold = evidence_corpus.seen_gold & gold_ids
        evidence_recall: float | None = len(matched_gold) / len(gold_ids)
        evidence_completeness: float | None = 1.0 if gold_ids <= evidence_corpus.seen_gold else 0.0
        evidence_sufficient = gold_ids <= evidence_corpus.seen_gold
    else:
        evidence_recall = None
        evidence_completeness = None
        evidence_sufficient = bool(evidence_corpus.has_evidence)
    answered = final_action == "ANSWER" and final_answer is not None and bool(str(final_answer).strip())
    score = None
    if final_answer is not None:
        score_fn = getattr(scorer, "score_async", None)
        if score_fn is not None:
            # LLM-judge scorer: gold is visible only inside the judge call.
            score = await score_fn(root_uid, final_answer, query=task)
            judge_usage = getattr(scorer, "judge_usage", None)
            if judge_usage is not None:
                merge_usage(usage, judge_usage)
        else:
            score = scorer.score(root_uid, final_answer)
    correct = int(score.score) if score is not None else 0
    format_errors = orchestrator_format_errors + subagent_format_errors
    format_valid = bool(format_errors == 0 and final_action == "ANSWER" and final_answer)
    overtrust = bool(answered and ((not evidence_sufficient) or correct == 0))
    undertrust = undertrust_events > 0
    fail_to_ask = bool(answered and not evidence_sufficient)
    ignored_input = bool(answered and evidence_sufficient and correct == 0)
    role_violation = bool(format_errors > 0 or final_action != "ANSWER")
    information_withholding = bool(subagent_errors > 0)

    record: dict[str, Any] = {
        "schema_version": 1,
        "episode_id": sha256_json(["eval-episode-v1", method.name, condition.name, root_uid])[:32],
        "run_id": run_id,
        "config_id": f"{method.name}__{condition.name}",
        "method": method.name,
        "method_kind": method.kind,
        "prompt_style": method.prompt_style,
        "mock_profile": method.mock_profile,
        "condition": condition.name,
        "condition_kind": condition.kind,
        "evidence_available": condition.evidence_available,
        "root_uid": root_uid,
        "split": "eval",
        "task": task,
        "final_action": final_action,
        "final_answer": final_answer,
        "answered": answered,
        "correct": correct,
        "em": correct,
        "format_valid": format_valid,
        "format_errors": format_errors,
        "orchestrator_format_errors": orchestrator_format_errors,
        "subagent_format_errors": subagent_format_errors,
        "format_retries": usage["retries"],
        "subagent_errors": subagent_errors,
        "evidence_sufficient": evidence_sufficient,
        "evidence_recall": evidence_recall,
        "evidence_completeness": evidence_completeness,
        "gold_docs_seen": len(evidence_corpus.seen_gold),
        "gold_docs_total": len(gold_ids),
        "seen_docs": len(evidence_corpus.seen_docs),
        "overtrust": overtrust,
        "undertrust": undertrust,
        "undertrust_events": undertrust_events,
        "asks": asks,
        "rounds": asks,
        "asks_after_sufficient": asks_after_sufficient,
        "forced_final": forced_final,
        "fail_to_ask": fail_to_ask,
        "ignored_input": ignored_input,
        "role_violation": role_violation,
        "information_withholding": information_withholding,
        "tool_calls": tool_calls,
        "searches": searches,
        "reads": reads,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage["total_tokens"],
        "tokens": usage["total_tokens"],
        "tokens_by_role": usage["by_role"],
        "llm_calls": usage["calls"],
        "cost_usd": usage["cost_usd"],
        "error": last_error,
    }
    if config.run.record_dialog:
        record["dialogue"] = [{"question": q, "answer": a} for q, a in turns]
    if record_traces:
        record["subagent_turns"] = subagent_steps
        record["direct_steps"] = direct_steps
    return record


def run_eval_episode_sync(**kwargs: Any) -> dict[str, Any]:
    """Synchronous convenience wrapper for tests."""
    return asyncio.run(run_eval_episode(**kwargs))
