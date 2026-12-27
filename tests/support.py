"""Shared helpers for the pytest suite (deterministic, offline, no GPU)."""
from __future__ import annotations

import copy
import json
import sys
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mas_labeling.config import LabelingConfig  # noqa: E402
from mas_labeling.data import generate_mock_dataset  # noqa: E402
from mas_labeling.runner import run_pipeline  # noqa: E402

SPLIT_SALT = "test-split-v1"


def _merge(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def make_config(
    roots_total: int,
    *,
    run: dict[str, Any] | None = None,
    sampling: dict[str, Any] | None = None,
    dedup: dict[str, Any] | None = None,
    cascade: dict[str, Any] | None = None,
    tools: dict[str, Any] | None = None,
    llm: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    tokenizer: dict[str, Any] | None = None,
    models: dict[str, Any] | None = None,
    projection: dict[str, Any] | None = None,
    target_pairs: int = 1,
) -> LabelingConfig:
    """Small deterministic labeling config (defaults: D=2, M=2, K=10, N=8, no tools)."""
    raw: dict[str, Any] = {
        "run": {
            "name": "pytest",
            "seed": 42,
            "target_pairs": target_pairs,
            "roots_total": roots_total,
            "workers": 1,
            "shard_count": 1,
            "claim_lease_seconds": 30,
            "root_max_attempts": 1,
            "require_projection_pass": False,
            "max_solver_samples": None,
            "max_labeling_usd": None,
            "max_labeling_tokens": None,
        },
        "sampling": {
            "K": 10,
            "N": 8,
            "tau": 0.7,
            "alpha": 0.5,
            "eps_ig": 0.05,
            "p_min": 0.6,
            "p_stop": 0.9,
            "delta_tie": 0.05,
            "M_max": 2,
            "D_max": 3,
            "B": 1200,
            "gate_mode": "strict",
            "m_depth_schedule": None,
            "early_stop_infeasible": True,
        },
        "dedup": {
            "exact": True,
            "near_duplicate": True,
            "near_dup_jaccard": 0.9,
            "max_pairs_per_root": 500,
            "near_dup_shingle_size": 3,
        },
        "models": {"default": {"provider": "mock", "model": "mock-70b"}},
        "llm": {
            "max_concurrency": 32,
            "role_concurrency": {"orchestrator": 16, "subagent": 16, "solver": 32},
            "requests_per_minute": 100_000,
            "tokens_per_minute": None,
            "format_retries": 1,
            "backoff_base_seconds": 0.01,
            "backoff_max_seconds": 0.05,
        },
        "tokenizer": {"kind": "simple"},
        "tools": {"kind": "none"},
        "data": {"eval_fraction": 0.2, "split_salt": SPLIT_SALT},
        "cascade": {"mode": "off", "screen_min_p_pre": 0.25},
        "projection": {"m_eff": 2.0, "dedup_retention": 1.0},
    }
    overrides = {
        "run": run,
        "sampling": sampling,
        "dedup": dedup,
        "cascade": cascade,
        "tools": tools,
        "llm": llm,
        "data": data,
        "tokenizer": tokenizer,
        "models": models,
        "projection": projection,
    }
    for key, override in overrides.items():
        raw[key] = _merge(raw[key], override)
    return LabelingConfig.model_validate(raw)


def make_mock_dataset(out_dir: str | Path, n_roots: int = 5) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    generate_mock_dataset(out, n_roots=n_roots, salt=SPLIT_SALT, eval_fraction=0.2)
    return out


@dataclass
class SmallRun:
    result: dict[str, Any]
    config: LabelingConfig
    run_dir: Path
    data_dir: Path

    @property
    def report(self) -> dict[str, Any]:
        return self.result["report"]

    @property
    def db_path(self) -> Path:
        return self.run_dir / "labeling.sqlite3"

    @property
    def export_dir(self) -> Path:
        return self.run_dir / "export"


def run_small(
    tmp_path: Path,
    *,
    n_roots: int = 5,
    sampling: dict[str, Any] | None = None,
    run: dict[str, Any] | None = None,
    dedup: dict[str, Any] | None = None,
    cascade: dict[str, Any] | None = None,
    target_pairs: int = 1,
    mock_options: dict[str, Any] | None = None,
    config: LabelingConfig | None = None,
    data_dir: Path | None = None,
    name: str = "run",
    fresh: bool = True,
    do_export: bool = True,
    do_report: bool = True,
) -> SmallRun:
    """Create a mock dataset and run the full pipeline via run_pipeline()."""
    if data_dir is None:
        data_dir = make_mock_dataset(tmp_path / "data", n_roots=n_roots)
    if config is None:
        config = make_config(
            n_roots,
            sampling=sampling,
            run=run,
            dedup=dedup,
            cascade=cascade,
            target_pairs=target_pairs,
        )
    run_dir = tmp_path / "runs" / name
    result = run_pipeline(
        config,
        data_dir=data_dir,
        run_dir=run_dir,
        fresh=fresh,
        mock_options=mock_options,
        do_export=do_export,
        do_report=do_report,
    )
    return SmallRun(result=result, config=config, run_dir=run_dir, data_dir=data_dir)


class MockOpenAIServer:
    """Tiny local HTTP server implementing GET /v1/models and POST /v1/chat/completions.

    Used to test endpoint pooling, failover, concurrency limits and the
    check-endpoints preflight without touching external networks.
    """

    def __init__(
        self,
        *,
        model: str = "test-model",
        content: str = '{"answer":"ok"}',
        fail_first: int = 0,
        fail_status: int = 500,
        chat_status: int = 200,
        models_status: int = 200,
        delay: float = 0.0,
    ):
        self.model = model
        self.content = content
        self.fail_first = int(fail_first)
        self.fail_status = int(fail_status)
        self.chat_status = int(chat_status)
        self.models_status = int(models_status)
        self.delay = float(delay)
        self.lock = threading.Lock()
        self.chat_requests: list[dict[str, Any]] = []
        self.models_requests = 0
        self.failed = 0
        self.active = 0
        self.max_active = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> "MockOpenAIServer":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return None

            def _send_json(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.rstrip("/").endswith("/models"):
                    with outer.lock:
                        outer.models_requests += 1
                    if outer.models_status != 200:
                        self._send_json(
                            outer.models_status,
                            {"error": {"message": "models unavailable", "type": "server_error"}},
                        )
                        return
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": outer.model,
                                    "object": "model",
                                    "created": 0,
                                    "owned_by": "mock",
                                }
                            ],
                        },
                    )
                    return
                self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:  # noqa: N802
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    self._send_json(404, {"error": {"message": "not found"}})
                    return
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    request = json.loads(raw.decode("utf-8"))
                except ValueError:
                    request = {}
                with outer.lock:
                    outer.chat_requests.append(
                        {
                            "body": request,
                            "authorization": self.headers.get("Authorization"),
                        }
                    )
                    outer.active += 1
                    outer.max_active = max(outer.max_active, outer.active)
                    should_fail = outer.failed < outer.fail_first
                    if should_fail:
                        outer.failed += 1
                try:
                    if outer.delay > 0:
                        time.sleep(outer.delay)
                    if should_fail:
                        self._send_json(
                            outer.fail_status,
                            {"error": {"message": "injected failure", "type": "server_error"}},
                        )
                        return
                    if outer.chat_status != 200:
                        self._send_json(
                            outer.chat_status,
                            {"error": {"message": "chat unavailable", "type": "server_error"}},
                        )
                        return
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion",
                            "created": 0,
                            "model": request.get("model") or outer.model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": outer.content},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 6,
                                "completion_tokens": 3,
                                "total_tokens": 9,
                            },
                        },
                    )
                finally:
                    with outer.lock:
                        outer.active -= 1

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._server = None
        self._thread = None


@contextmanager
def mock_openai_server(**kwargs: Any):
    with MockOpenAIServer(**kwargs) as server:
        yield server
