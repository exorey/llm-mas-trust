"""SQLite storage, checkpoints, cache, budget ledger, and work queue.

SQLite WAL is the default single-host backend.  Writes are short transactions;
horizontal workers can share the database file on one host, and every root is
assigned to a deterministic shard.  The engine holds no forest in memory.
"""
from __future__ import annotations

import json
import os
import re
import socket
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .utils import utc_now

SCHEMA_VERSION = 1


class Storage:
    def __init__(self, db_path: str | Path, *, busy_timeout: float = 30.0):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path), timeout=busy_timeout, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout * 1000)}")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS roots (
                    root_uid TEXT PRIMARY KEY,
                    origin_root_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    query TEXT NOT NULL,
                    corpus_id TEXT NOT NULL,
                    split TEXT NOT NULL CHECK(split IN ('train','eval')),
                    lineage_json TEXT NOT NULL,
                    shard INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    claimed_by TEXT,
                    lease_until REAL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_roots_claim ON roots(status, shard, lease_until, root_uid);
                CREATE INDEX IF NOT EXISTS idx_roots_split ON roots(split, status);

                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    root_uid TEXT NOT NULL,
                    parent_node_id TEXT,
                    depth INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    stop_reason TEXT,
                    result_json TEXT NOT NULL,
                    error TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_nodes_root ON nodes(root_uid, depth, node_id);

                CREATE TABLE IF NOT EXISTS pairs (
                    pair_id TEXT PRIMARY KEY,
                    root_uid TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    parent_node_id TEXT,
                    child_node_id TEXT,
                    candidate_idx INTEGER NOT NULL,
                    depth INTEGER NOT NULL,
                    selection_order INTEGER NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    pair_hash TEXT NOT NULL,
                    state_hash_pre TEXT NOT NULL,
                    state_hash_post TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_pairs_root ON pairs(root_uid, depth, node_id, selection_order);
                CREATE INDEX IF NOT EXISTS idx_pairs_node ON pairs(node_id, selection_order);
                CREATE INDEX IF NOT EXISTS idx_pairs_hash ON pairs(root_uid, pair_hash);

                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    state_hash TEXT,
                    sample_slot TEXT,
                    sample_idx INTEGER,
                    request_hash TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    provider TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tool_cache (
                    cache_key TEXT PRIMARY KEY,
                    corpus_version TEXT NOT NULL,
                    action TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS budget_reservations (
                    root_uid TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    amount INTEGER NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending','committed','released')),
                    actual INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (root_uid, node_id)
                );
                CREATE INDEX IF NOT EXISTS idx_budget_root_status ON budget_reservations(root_uid, status);

                CREATE TABLE IF NOT EXISTS model_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    root_uid TEXT,
                    node_id TEXT,
                    role TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL DEFAULT 0,
                    request_id TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_model_calls_root ON model_calls(root_uid);

                CREATE TABLE IF NOT EXISTS cost_reservations (
                    reservation_id TEXT PRIMARY KEY,
                    reserved_tokens INTEGER NOT NULL,
                    reserved_usd REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'reserved',
                    owner TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS run_ledger (
                    kind TEXT PRIMARY KEY,
                    reserved REAL NOT NULL DEFAULT 0,
                    spent REAL NOT NULL DEFAULT 0
                );
                INSERT OR IGNORE INTO run_ledger(kind, reserved, spent) VALUES ('tokens', 0, 0);
                INSERT OR IGNORE INTO run_ledger(kind, reserved, spent) VALUES ('usd', 0, 0);

                CREATE TABLE IF NOT EXISTS dead_letters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    root_uid TEXT NOT NULL,
                    node_id TEXT,
                    error TEXT NOT NULL,
                    payload_json TEXT,
                    resolved INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_dead_root ON dead_letters(root_uid, resolved);

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    root_uid TEXT,
                    node_id TEXT,
                    kind TEXT NOT NULL,
                    payload_json TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Lightweight in-place migration for databases created before the
            # cost reservation owner column existed.
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(cost_reservations)").fetchall()
            }
            if "owner" not in cols:
                self._conn.execute("ALTER TABLE cost_reservations ADD COLUMN owner TEXT")
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                (json.dumps(str(SCHEMA_VERSION)),),
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('created_at', ?)",
                (json.dumps(utc_now()),),
            )

    # ------------------------------------------------------------------ meta
    def set_meta(self, key: str, value: Any) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value, ensure_ascii=False, sort_keys=True)),
            )

    def get_meta(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    # ------------------------------------------------------------------ roots
    def register_roots(self, roots: list[dict], shard_count: int) -> int:
        from .utils import stable_int

        now = utc_now()
        inserted = 0
        with self._tx() as conn:
            for root in roots:
                shard = stable_int(root["root_uid"]) % max(1, shard_count)
                cur = conn.execute(
                    """
                    INSERT INTO roots(root_uid, origin_root_id, provider, query, corpus_id, split,
                                      lineage_json, shard, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?)
                    ON CONFLICT(root_uid) DO NOTHING
                    """,
                    (
                        root["root_uid"],
                        root["origin_root_id"],
                        root.get("provider", "unknown"),
                        root["query"],
                        root.get("corpus_id", "default"),
                        root["split"],
                        json.dumps(root.get("lineage", []), ensure_ascii=False),
                        shard,
                        now,
                        now,
                    ),
                )
                inserted += int(cur.rowcount > 0)
        return inserted

    def count_roots(self, split: str | None = None, status: str | None = None) -> int:
        clauses, params = [], []
        if split is not None:
            clauses.append("split=?")
            params.append(split)
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock:
            return int(self._conn.execute(f"SELECT COUNT(*) AS c FROM roots{where}", params).fetchone()["c"])

    def root_status_counts(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        with self._lock:
            rows = self._conn.execute(
                "SELECT split, status, COUNT(*) AS c FROM roots GROUP BY split, status"
            ).fetchall()
        for row in rows:
            out.setdefault(row["split"], {})[row["status"]] = int(row["c"])
        return out

    def get_root(self, root_uid: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM roots WHERE root_uid=?", (root_uid,)).fetchone()
        return self._root_row(row) if row else None

    @staticmethod
    def _root_row(row: sqlite3.Row) -> dict:
        result = dict(row)
        result["lineage"] = json.loads(result.pop("lineage_json") or "[]")
        return result

    def claim_next_root(
        self,
        *,
        shard_index: int,
        worker_id: str,
        lease_seconds: int,
        split: str = "train",
    ) -> dict | None:
        now_epoch = time.time()
        now = utc_now()
        with self._tx() as conn:
            row = conn.execute(
                """
                SELECT root_uid FROM roots
                WHERE shard=? AND split=?
                  AND (status='queued' OR (status='running' AND (lease_until IS NULL OR lease_until < ?)))
                ORDER BY root_uid
                LIMIT 1
                """,
                (shard_index, split, now_epoch),
            ).fetchone()
            if row is None:
                return None
            uid = str(row["root_uid"])
            conn.execute(
                """
                UPDATE roots
                SET status='running', claimed_by=?, lease_until=?, attempts=attempts+1, updated_at=?
                WHERE root_uid=?
                """,
                (worker_id, now_epoch + lease_seconds, now, uid),
            )
            claimed = conn.execute("SELECT * FROM roots WHERE root_uid=?", (uid,)).fetchone()
            return self._root_row(claimed)

    def renew_lease(self, root_uid: str, worker_id: str, lease_seconds: int) -> bool:
        """Extend a worker's lease. Returns False if the lease was lost."""
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE roots SET lease_until=?, updated_at=? WHERE root_uid=? AND claimed_by=? AND status='running'",
                (time.time() + lease_seconds, utc_now(), root_uid, worker_id),
            )
            return int(cur.rowcount) > 0

    def release_root(
        self,
        root_uid: str,
        *,
        worker_id: str | None = None,
        error: str | None = None,
    ) -> bool:
        """Return a claimed root to the queue without counting it as dead.

        Pending node reservations are deliberately kept: a resumed worker
        reuses them, so cached solver samples are never charged twice and the
        run budget stays conservative.  When `worker_id` is supplied the update
        only applies if this worker still owns the root, so a worker that lost
        its lease can never requeue another live worker's root.
        """
        now = utc_now()
        with self._tx() as conn:
            if worker_id is None:
                cur = conn.execute(
                    """
                    UPDATE roots SET status='queued', claimed_by=NULL, lease_until=NULL, error=?,
                                     updated_at=? WHERE root_uid=? AND status='running'
                    """,
                    (error[:4000] if error else None, now, root_uid),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE roots SET status='queued', claimed_by=NULL, lease_until=NULL, error=?,
                                     updated_at=? WHERE root_uid=? AND status='running' AND claimed_by=?
                    """,
                    (error[:4000] if error else None, now, root_uid, worker_id),
                )
            return int(cur.rowcount) > 0

    def mark_root_done(self, root_uid: str, worker_id: str | None = None) -> bool:
        now = utc_now()
        with self._tx() as conn:
            if worker_id is None:
                cur = conn.execute(
                    """
                    UPDATE roots SET status='done', claimed_by=NULL, lease_until=NULL, error=NULL,
                                     updated_at=?, completed_at=? WHERE root_uid=? AND status='running'
                    """,
                    (now, now, root_uid),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE roots SET status='done', claimed_by=NULL, lease_until=NULL, error=NULL,
                                     updated_at=?, completed_at=?
                    WHERE root_uid=? AND status='running' AND claimed_by=?
                    """,
                    (now, now, root_uid, worker_id),
                )
            return int(cur.rowcount) > 0

    def mark_root_dead(self, root_uid: str, error: str, worker_id: str | None = None) -> bool:
        now = utc_now()
        with self._tx() as conn:
            if worker_id is None:
                cur = conn.execute(
                    """
                    UPDATE roots SET status='dead', claimed_by=NULL, lease_until=NULL, error=?,
                                     updated_at=? WHERE root_uid=? AND status='running'
                    """,
                    (error[:4000], now, root_uid),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE roots SET status='dead', claimed_by=NULL, lease_until=NULL, error=?,
                                     updated_at=? WHERE root_uid=? AND status='running' AND claimed_by=?
                    """,
                    (error[:4000], now, root_uid, worker_id),
                )
            if int(cur.rowcount) > 0:
                conn.execute(
                    "INSERT INTO dead_letters(root_uid, error, created_at) VALUES (?, ?, ?)",
                    (root_uid, error[:8000], now),
                )
                return True
            return False

    def requeue_dead_roots(self) -> int:
        now = utc_now()
        with self._tx() as conn:
            uids = [
                row["root_uid"]
                for row in conn.execute(
                    "SELECT root_uid FROM roots WHERE status='dead' AND split='train'"
                ).fetchall()
            ]
            cur = conn.execute(
                """
                UPDATE roots SET status='queued', claimed_by=NULL, lease_until=NULL, error=NULL, updated_at=?
                WHERE status='dead' AND split='train'
                """,
                (now,),
            )
            for uid in uids:
                conn.execute(
                    "UPDATE dead_letters SET resolved=1 WHERE root_uid=? AND resolved=0", (uid,)
                )
            return int(cur.rowcount)

    @staticmethod
    def _owner_pid(owner: str | None) -> int | None:
        if not owner:
            return None
        match = re.search(r"@pid(\d+)", owner)
        return int(match.group(1)) if match else None

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    def recover_stale_work(self) -> dict[str, int]:
        """Reclaim roots and release cost reservations of dead processes.

        Called once at the start of every engine run.  A root is reclaimed when
        its lease has expired OR its owning worker process (encoded as
        ``@pid<N>`` in claimed_by) is no longer alive on this host.  This makes
        kill -> resume immediate rather than waiting for the full lease, while
        keeping live sibling worker processes (horizontal workers on one host)
        untouched.  Pending node budget reservations are preserved.
        """
        now_epoch = time.time()
        now = utc_now()
        host = socket.gethostname()
        roots_released = 0
        reservations_released = 0
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT root_uid, claimed_by, lease_until FROM roots WHERE status='running'"
            ).fetchall()
            for row in rows:
                claimed_by = row["claimed_by"]
                lease_until = row["lease_until"]
                pid = self._owner_pid(claimed_by)
                same_host = (claimed_by is None) or claimed_by.endswith(f"@host{host}")
                dead_owner = (
                    claimed_by is None
                    or (same_host and (pid is None or not self._pid_alive(pid)))
                )
                expired = lease_until is None or float(lease_until) < now_epoch
                if dead_owner or expired:
                    cur = conn.execute(
                        """
                        UPDATE roots SET status='queued', claimed_by=NULL, lease_until=NULL,
                                         error=COALESCE(error, 'recovered_stale_lease'), updated_at=?
                        WHERE root_uid=? AND status='running'
                        """,
                        (now, row["root_uid"]),
                    )
                    roots_released += int(cur.rowcount)
            cost_rows = conn.execute(
                "SELECT reservation_id, reserved_tokens, reserved_usd, owner FROM cost_reservations WHERE status='reserved'"
            ).fetchall()
            for row in cost_rows:
                owner = row["owner"]
                pid = self._owner_pid(owner)
                same_host = (owner is None) or owner.endswith(f"@host{host}")
                owner_dead = (
                    owner is None or not same_host or pid is None or not self._pid_alive(pid)
                )
                if not owner_dead:
                    continue
                conn.execute(
                    "UPDATE cost_reservations SET status='released', updated_at=? WHERE reservation_id=?",
                    (now, row["reservation_id"]),
                )
                conn.execute(
                    "UPDATE run_ledger SET reserved=MAX(0, reserved-?) WHERE kind='tokens'",
                    (float(row["reserved_tokens"]),),
                )
                conn.execute(
                    "UPDATE run_ledger SET reserved=MAX(0, reserved-?) WHERE kind='usd'",
                    (float(row["reserved_usd"]),),
                )
                reservations_released += 1
        return {
            "roots_released": roots_released,
            "cost_reservations_released": reservations_released,
        }

    def list_roots(self, split: str | None = None) -> list[dict]:
        where, params = (" WHERE split=?", [split]) if split else ("", [])
        with self._lock:
            rows = self._conn.execute(f"SELECT * FROM roots{where} ORDER BY root_uid", params).fetchall()
        return [self._root_row(r) for r in rows]

    # ------------------------------------------------------------------ nodes
    def get_node(self, node_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["result"] = json.loads(result.pop("result_json"))
        return result

    def commit_node(
        self,
        *,
        root_uid: str,
        node_id: str,
        parent_node_id: str | None,
        depth: int,
        stop_reason: str | None,
        result: dict,
        pairs: list[dict] | None = None,
        actual_solver_samples: int | None = None,
    ) -> None:
        """Atomically checkpoint node data, selected pairs, and budget actuals."""
        now = utc_now()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO nodes(node_id, root_uid, parent_node_id, depth, status, stop_reason, result_json, updated_at)
                VALUES (?, ?, ?, ?, 'complete', ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    stop_reason=excluded.stop_reason, result_json=excluded.result_json,
                    status='complete', updated_at=excluded.updated_at
                """,
                (node_id, root_uid, parent_node_id, depth, stop_reason, json.dumps(result, ensure_ascii=False), now),
            )
            for pair in pairs or []:
                conn.execute(
                    """
                    INSERT INTO pairs(pair_id, root_uid, node_id, parent_node_id, child_node_id, candidate_idx,
                                      depth, selection_order, question, answer, pair_hash, state_hash_pre,
                                      state_hash_post, metrics_json, record_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(pair_id) DO UPDATE SET
                        record_json=excluded.record_json, metrics_json=excluded.metrics_json,
                        state_hash_post=excluded.state_hash_post
                    """,
                    (
                        pair["pair_id"],
                        pair["root_uid"],
                        pair["node_id"],
                        pair.get("parent_node_id"),
                        pair.get("child_node_id"),
                        pair["candidate_idx"],
                        pair["depth"],
                        pair["selection_order"],
                        pair["question"],
                        pair["answer"],
                        pair["pair_hash"],
                        pair["state_hash_pre"],
                        pair["state_hash_post"],
                        json.dumps(pair["metrics"], ensure_ascii=False, sort_keys=True),
                        json.dumps(pair["record"], ensure_ascii=False, sort_keys=True),
                        now,
                    ),
                )
            if actual_solver_samples is not None:
                conn.execute(
                    """
                    UPDATE budget_reservations
                    SET status='committed', actual=?, updated_at=?
                    WHERE root_uid=? AND node_id=? AND status='pending'
                    """,
                    (int(actual_solver_samples), now, root_uid, node_id),
                )

    def get_pairs_for_node(self, node_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM pairs WHERE node_id=? ORDER BY selection_order", (node_id,)
            ).fetchall()
        return [self._pair_row(r) for r in rows]

    @staticmethod
    def _pair_row(row: sqlite3.Row) -> dict:
        result = dict(row)
        result["metrics"] = json.loads(result.pop("metrics_json"))
        result["record"] = json.loads(result.pop("record_json"))
        return result

    def get_pairs_for_root(self, root_uid: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM pairs WHERE root_uid=? ORDER BY depth, node_id, selection_order", (root_uid,)
            ).fetchall()
        return [self._pair_row(r) for r in rows]

    def count_pairs_for_root(self, root_uid: str) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM pairs WHERE root_uid=?", (root_uid,)).fetchone()
        return int(row["c"])

    def count_all_pairs(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM pairs").fetchone()
        return int(row["c"])

    # ------------------------------------------------------------------ budget
    def reserve_node_budget(
        self,
        *,
        root_uid: str,
        node_id: str,
        amount: int,
        b_root: int,
        max_total_samples: int | None = None,
    ) -> tuple[bool, str]:
        """Atomically reserve a full node round.  Idempotent for a pending node."""
        now = utc_now()
        with self._tx() as conn:
            existing = conn.execute(
                "SELECT status, amount FROM budget_reservations WHERE root_uid=? AND node_id=?",
                (root_uid, node_id),
            ).fetchone()
            if existing is not None:
                if existing["status"] == "pending":
                    return True, "existing_reservation"
                return False, "reservation_not_pending"
            row = conn.execute(
                """
                SELECT COALESCE(SUM(CASE WHEN status='committed' THEN actual ELSE 0 END), 0) AS used,
                       COALESCE(SUM(CASE WHEN status='pending' THEN amount ELSE 0 END), 0) AS pending
                FROM budget_reservations WHERE root_uid=?
                """,
                (root_uid,),
            ).fetchone()
            remaining = b_root - int(row["used"]) - int(row["pending"])
            if remaining < amount:
                return False, f"root_budget: remaining={remaining} < {amount}"
            if max_total_samples is not None:
                total = conn.execute(
                    """
                    SELECT COALESCE(SUM(CASE WHEN status='committed' THEN actual ELSE 0 END), 0) +
                           COALESCE(SUM(CASE WHEN status='pending' THEN amount ELSE 0 END), 0) AS c
                    FROM budget_reservations
                    """
                ).fetchone()["c"]
                if int(total) + amount > max_total_samples:
                    return False, f"run_budget: total={int(total)} + {amount} > {max_total_samples}"
            conn.execute(
                """
                INSERT INTO budget_reservations(root_uid, node_id, amount, status, created_at, updated_at)
                VALUES (?, ?, ?, 'pending', ?, ?)
                """,
                (root_uid, node_id, int(amount), now, now),
            )
            return True, "reserved"

    def release_node_reservation(self, root_uid: str, node_id: str) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                UPDATE budget_reservations SET status='released', updated_at=?
                WHERE root_uid=? AND node_id=? AND status='pending'
                """,
                (utc_now(), root_uid, node_id),
            )

    def samples_used_for_root(self, root_uid: str) -> int:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(CASE WHEN status='committed' THEN actual ELSE 0 END), 0) AS used,
                       COALESCE(SUM(CASE WHEN status='committed' THEN actual ELSE 0 END), 0) +
                       COALESCE(SUM(CASE WHEN status='pending' THEN amount ELSE 0 END), 0) AS occupied
                FROM budget_reservations WHERE root_uid=?
                """,
                (root_uid,),
            ).fetchone()
        return int(row["used"])

    def budget_totals(self) -> dict[str, int]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(CASE WHEN status='committed' THEN actual ELSE 0 END), 0) AS used,
                       COALESCE(SUM(CASE WHEN status='pending' THEN amount ELSE 0 END), 0) AS pending
                FROM budget_reservations
                """
            ).fetchone()
        return {"samples_used": int(row["used"]), "samples_pending": int(row["pending"])}

    # ------------------------------------------------------------------ cache
    def get_llm_cache(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM llm_cache WHERE cache_key=?", (key,)).fetchone()
        if row is None:
            return None
        return {
            "text": json.loads(row["response_json"])["text"],
            "prompt_tokens": int(row["prompt_tokens"]),
            "completion_tokens": int(row["completion_tokens"]),
            "provider": str(row["provider"]),
            "model": str(row["model"]),
        }

    def put_llm_cache(
        self,
        *,
        cache_key: str,
        role: str,
        model: str,
        prompt_version: str,
        state_hash: str | None,
        sample_slot: str | None,
        sample_idx: int | None,
        request_hash: str,
        text: str,
        prompt_tokens: int,
        completion_tokens: int,
        provider: str,
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO llm_cache(cache_key, role, model, prompt_version, state_hash,
                    sample_slot, sample_idx, request_hash, response_json, prompt_tokens,
                    completion_tokens, provider, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    role,
                    model,
                    prompt_version,
                    state_hash,
                    sample_slot,
                    sample_idx,
                    request_hash,
                    json.dumps({"text": text}, ensure_ascii=False),
                    int(prompt_tokens),
                    int(completion_tokens),
                    provider,
                    utc_now(),
                ),
            )

    def get_tool_cache(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT result_json FROM tool_cache WHERE cache_key=?", (key,)).fetchone()
        return json.loads(row["result_json"]) if row else None

    def put_tool_cache(self, *, cache_key: str, corpus_version: str, action: str, payload_hash: str, result: dict) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO tool_cache(cache_key, corpus_version, action, payload_hash, result_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cache_key, corpus_version, action, payload_hash, json.dumps(result, ensure_ascii=False), utc_now()),
            )

    def record_llm_success(
        self,
        *,
        cache: dict[str, Any],
        call: dict[str, Any],
        cost: dict[str, Any] | None = None,
    ) -> None:
        """Atomically persist cache entry, model-call log, and cost reconciliation.

        One short transaction per live LLM call avoids three separate commits on
        the hot path (important for the 300k+ call mock/load and real runs).
        """
        now = utc_now()
        with self._tx() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO llm_cache(cache_key, role, model, prompt_version, state_hash,
                    sample_slot, sample_idx, request_hash, response_json, prompt_tokens,
                    completion_tokens, provider, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache["cache_key"],
                    cache["role"],
                    cache["model"],
                    cache["prompt_version"],
                    cache.get("state_hash"),
                    cache.get("sample_slot"),
                    cache.get("sample_idx"),
                    cache["request_hash"],
                    json.dumps({"text": cache["text"]}, ensure_ascii=False),
                    int(cache["prompt_tokens"]),
                    int(cache["completion_tokens"]),
                    cache["provider"],
                    now,
                ),
            )
            if cost is not None:
                row = conn.execute(
                    "SELECT reserved_tokens, reserved_usd, status FROM cost_reservations WHERE reservation_id=?",
                    (cost["reservation_id"],),
                ).fetchone()
                if row is not None and row["status"] == "reserved":
                    conn.execute(
                        "UPDATE cost_reservations SET status='settled', updated_at=? WHERE reservation_id=?",
                        (now, cost["reservation_id"]),
                    )
                    conn.execute(
                        "UPDATE run_ledger SET reserved=MAX(0, reserved-?) WHERE kind='tokens'",
                        (float(row["reserved_tokens"]),),
                    )
                    conn.execute(
                        "UPDATE run_ledger SET reserved=MAX(0, reserved-?) WHERE kind='usd'",
                        (float(row["reserved_usd"]),),
                    )
                    conn.execute(
                        "UPDATE run_ledger SET spent=spent+? WHERE kind='tokens'",
                        (float(cost["actual_tokens"]),),
                    )
                    conn.execute(
                        "UPDATE run_ledger SET spent=spent+? WHERE kind='usd'",
                        (float(cost["actual_usd"]),),
                    )
            conn.execute(
                """
                INSERT INTO model_calls(root_uid, node_id, role, model, prompt_tokens, completion_tokens,
                                        cost_usd, latency_ms, request_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    call.get("root_uid"),
                    call.get("node_id"),
                    call["role"],
                    call["model"],
                    int(call["prompt_tokens"]),
                    int(call["completion_tokens"]),
                    float(call.get("cost_usd", 0.0)),
                    float(call.get("latency_ms", 0.0)),
                    call.get("request_id"),
                    now,
                ),
            )

    # ------------------------------------------------------------------ cost ledger
    def reserve_cost(
        self,
        *,
        reservation_id: str,
        tokens: int,
        usd: float,
        token_cap: int | None,
        usd_cap: float | None,
        owner: str | None = None,
    ) -> tuple[bool, str]:
        now = utc_now()
        with self._tx() as conn:
            tok = conn.execute("SELECT reserved, spent FROM run_ledger WHERE kind='tokens'").fetchone()
            usd_row = conn.execute("SELECT reserved, spent FROM run_ledger WHERE kind='usd'").fetchone()
            if token_cap is not None and float(tok["reserved"] + tok["spent"]) + tokens > token_cap:
                return False, "run token budget exhausted"
            if usd_cap is not None and float(usd_row["reserved"] + usd_row["spent"]) + usd > usd_cap + 1e-12:
                return False, "run USD budget exhausted"
            conn.execute(
                """
                INSERT INTO cost_reservations(reservation_id, reserved_tokens, reserved_usd, status, owner, created_at, updated_at)
                VALUES (?, ?, ?, 'reserved', ?, ?, ?)
                """,
                (reservation_id, int(tokens), float(usd), owner, now, now),
            )
            conn.execute("UPDATE run_ledger SET reserved=reserved+? WHERE kind='tokens'", (float(tokens),))
            conn.execute("UPDATE run_ledger SET reserved=reserved+? WHERE kind='usd'", (float(usd),))
            return True, "reserved"

    def reconcile_cost(self, *, reservation_id: str, actual_tokens: int, actual_usd: float) -> None:
        now = utc_now()
        with self._tx() as conn:
            row = conn.execute(
                "SELECT reserved_tokens, reserved_usd, status FROM cost_reservations WHERE reservation_id=?",
                (reservation_id,),
            ).fetchone()
            if row is None or row["status"] != "reserved":
                return
            conn.execute(
                "UPDATE cost_reservations SET status='settled', updated_at=? WHERE reservation_id=?",
                (now, reservation_id),
            )
            conn.execute(
                "UPDATE run_ledger SET reserved=MAX(0, reserved-?) WHERE kind='tokens'",
                (float(row["reserved_tokens"]),),
            )
            conn.execute(
                "UPDATE run_ledger SET reserved=MAX(0, reserved-?) WHERE kind='usd'",
                (float(row["reserved_usd"]),),
            )
            conn.execute("UPDATE run_ledger SET spent=spent+? WHERE kind='tokens'", (float(actual_tokens),))
            conn.execute("UPDATE run_ledger SET spent=spent+? WHERE kind='usd'", (float(actual_usd),))

    def release_cost(self, reservation_id: str) -> None:
        now = utc_now()
        with self._tx() as conn:
            row = conn.execute(
                "SELECT reserved_tokens, reserved_usd, status FROM cost_reservations WHERE reservation_id=?",
                (reservation_id,),
            ).fetchone()
            if row is None or row["status"] != "reserved":
                return
            conn.execute(
                "UPDATE cost_reservations SET status='released', updated_at=? WHERE reservation_id=?",
                (now, reservation_id),
            )
            conn.execute(
                "UPDATE run_ledger SET reserved=MAX(0, reserved-?) WHERE kind='tokens'",
                (float(row["reserved_tokens"]),),
            )
            conn.execute(
                "UPDATE run_ledger SET reserved=MAX(0, reserved-?) WHERE kind='usd'",
                (float(row["reserved_usd"]),),
            )

    def log_model_call(
        self,
        *,
        root_uid: str | None,
        node_id: str | None,
        role: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        latency_ms: float = 0.0,
        request_id: str | None = None,
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                """
                INSERT INTO model_calls(root_uid, node_id, role, model, prompt_tokens, completion_tokens,
                                        cost_usd, latency_ms, request_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    root_uid,
                    node_id,
                    role,
                    model,
                    int(prompt_tokens),
                    int(completion_tokens),
                    float(cost_usd),
                    float(latency_ms),
                    request_id,
                    utc_now(),
                ),
            )

    def log_event(self, kind: str, *, root_uid: str | None = None, node_id: str | None = None, payload: dict | None = None) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO events(root_uid, node_id, kind, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (root_uid, node_id, kind, json.dumps(payload or {}, ensure_ascii=False), utc_now()),
            )

    # ------------------------------------------------------------------ report queries
    def node_status_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) AS c FROM nodes GROUP BY status").fetchall()
        return {row["status"]: int(row["c"]) for row in rows}

    def all_nodes_for_root(self, root_uid: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM nodes WHERE root_uid=? ORDER BY depth, node_id", (root_uid,)
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["result"] = json.loads(item.pop("result_json"))
            out.append(item)
        return out

    def usage_summary(self) -> dict[str, float]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(prompt_tokens),0) AS pin, COALESCE(SUM(completion_tokens),0) AS pout,
                       COALESCE(SUM(cost_usd),0) AS usd, COUNT(*) AS calls,
                       COALESCE(AVG(latency_ms),0) AS avg_latency
                FROM model_calls
                """
            ).fetchone()
            cached = self._conn.execute("SELECT COUNT(*) AS c FROM llm_cache").fetchone()["c"]
            tcached = self._conn.execute("SELECT COUNT(*) AS c FROM tool_cache").fetchone()["c"]
        return {
            "input_tokens": int(row["pin"]),
            "output_tokens": int(row["pout"]),
            "cost_usd": float(row["usd"]),
            "model_calls": int(row["calls"]),
            "avg_latency_ms": float(row["avg_latency"]),
            "cache_entries": int(cached),
            "tool_cache_entries": int(tcached),
        }

    def usage_by_role(self) -> dict[str, dict[str, float]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT role, COUNT(*) AS calls, COALESCE(SUM(prompt_tokens),0) AS input_tokens,
                       COALESCE(SUM(completion_tokens),0) AS output_tokens,
                       COALESCE(SUM(cost_usd),0) AS cost_usd,
                       COALESCE(AVG(latency_ms),0) AS avg_latency_ms
                FROM model_calls GROUP BY role
                """
            ).fetchall()
        return {
            str(row["role"]): {
                "calls": int(row["calls"]),
                "input_tokens": int(row["input_tokens"]),
                "output_tokens": int(row["output_tokens"]),
                "cost_usd": float(row["cost_usd"]),
                "avg_latency_ms": float(row["avg_latency_ms"]),
            }
            for row in rows
        }

    def dead_letter_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) AS c FROM dead_letters WHERE resolved=0").fetchone()["c"])

    def add_dead_letter(self, root_uid: str, node_id: str | None, error: str, payload: dict | None = None) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO dead_letters(root_uid, node_id, error, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (root_uid, node_id, error[:8000], json.dumps(payload or {}, ensure_ascii=False), utc_now()),
            )
