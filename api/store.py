"""
api/store.py — SQLite session persistence for MathAgent FastAPI console.

Stores modeling sessions, GraphState snapshots, activity logs, metrics, and
masked BYOK configuration metadata (never persists plaintext API keys).
"""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from utils.data_loader import get_session_inputs_dir
from utils.llm_factory import mask_llm_config

_BASE64_DATA_RE = re.compile(r"data:image/[^;]+;base64,[A-Za-z0-9+/=]{80,}")
_LONG_B64_RE = re.compile(r"[A-Za-z0-9+/=]{240,}")
_MAX_LOGS = 500


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sanitize_log_line(line: str) -> str:
    """Strip long base64 payloads from log strings before persisting or streaming."""
    text = str(line or "")
    text = _BASE64_DATA_RE.sub("[image_base64 omitted]", text)
    text = _LONG_B64_RE.sub(
        lambda m: f"[base64 omitted ({len(m.group(0))} chars)]",
        text,
    )
    return text


def _derive_title(problem_text: str, explicit_title: str | None = None) -> str:
    if explicit_title and explicit_title.strip():
        return explicit_title.strip()[:80]
    first_line = next(
        (ln.strip() for ln in (problem_text or "").splitlines() if ln.strip()),
        "",
    )
    if not first_line:
        return "未命名建模会话"
    return (first_line[:36] + "…") if len(first_line) > 36 else first_line


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _extract_models(state: dict) -> list[str]:
    m_out = (state.get("modeler_result") or {}).get("output", {})
    models = m_out.get("recommended_models") or []
    return [m.get("name", "") for m in models if isinstance(m, dict) and m.get("name")]


def _summarize_row(row: sqlite3.Row) -> dict[str, Any]:
    state = _json_loads(row["state_json"], {})
    problem = row["problem_text"] or ""
    return {
        "id": row["id"],
        "title": row["title"],
        "preset_id": row["preset_id"],
        "status": row["status"],
        "current_stage": row["current_stage"],
        "execution_mode": row["execution_mode"],
        "needs_review": bool(row["needs_review"]),
        "problem_preview": (problem[:100] + "…") if len(problem) > 100 else problem,
        "metrics": state.get("metrics") or {},
        "models": _extract_models(state),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _row_to_session(row: sqlite3.Row) -> dict[str, Any]:
    state = _json_loads(row["state_json"], {})
    logs = _json_loads(row["logs_json"], [])
    llm_meta = _json_loads(row["llm_meta_json"], {})
    return {
        "id": row["id"],
        "title": row["title"],
        "problem_text": row["problem_text"],
        "preset_id": row["preset_id"],
        "status": row["status"],
        "current_stage": row["current_stage"],
        "execution_mode": row["execution_mode"],
        "needs_review": bool(row["needs_review"]),
        "metrics": state.get("metrics") or {},
        "state": state,
        "logs": logs,
        "llm_meta": llm_meta,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


class SessionStore:
    """Thread-safe SQLite session storage for MathAgent."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path or (Path(config.TMP_DIR) / "mathagent_sessions.db"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        problem_text TEXT NOT NULL DEFAULT '',
                        preset_id TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL DEFAULT 'idle',
                        current_stage TEXT NOT NULL DEFAULT 'init',
                        execution_mode TEXT NOT NULL DEFAULT 'auto',
                        needs_review INTEGER NOT NULL DEFAULT 0,
                        state_json TEXT NOT NULL DEFAULT '{}',
                        logs_json TEXT NOT NULL DEFAULT '[]',
                        llm_meta_json TEXT NOT NULL DEFAULT '{}',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

    def create_session(
        self,
        title: str | None = None,
        problem_text: str = "",
        preset_id: str = "",
        execution_mode: str = "auto",
        initial_state: dict[str, Any] | None = None,
        session_id: str | None = None,
        llm_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sid = session_id or uuid.uuid4().hex[:12]
        now = _now_iso()
        mode = execution_mode if execution_mode in ("auto", "step_by_step") else "auto"
        state = dict(initial_state or {})
        state.setdefault("problem_text", problem_text)
        state.setdefault("session_id", sid)
        state.setdefault("execution_mode", mode)
        state.setdefault("status", "idle")
        state.setdefault("current_stage", "init")
        state.setdefault("data_files", [])
        state.setdefault("data_context", "")
        state.setdefault("human_feedback", {})
        state.setdefault("error_log", [])
        state.setdefault("needs_review", False)
        state.setdefault("metrics", {})

        masked_meta = mask_llm_config(llm_meta) if llm_meta else {}
        eff_title = _derive_title(problem_text, title)

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        id, title, problem_text, preset_id, status, current_stage,
                        execution_mode, needs_review, state_json, logs_json,
                        llm_meta_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        eff_title,
                        problem_text,
                        preset_id or "",
                        state.get("status", "idle"),
                        state.get("current_stage", "init"),
                        mode,
                        1 if state.get("needs_review") else 0,
                        _json_dumps(state),
                        "[]",
                        _json_dumps(masked_meta),
                        now,
                        now,
                    ),
                )
                conn.commit()
        return self.get_session(sid)  # type: ignore[return-value]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE id = ?", (session_id,)
                ).fetchone()
                return _row_to_session(row) if row else None

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                return [_summarize_row(r) for r in rows]

    def update_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        problem_text: str | None = None,
        status: str | None = None,
        current_stage: str | None = None,
        execution_mode: str | None = None,
        needs_review: bool | None = None,
        state: dict[str, Any] | None = None,
        logs: list[str] | None = None,
        llm_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            existing = self.get_session(session_id)
            if not existing:
                return None

            new_state = state if state is not None else existing["state"]
            new_problem = (
                problem_text if problem_text is not None else existing["problem_text"]
            )
            if problem_text is not None and isinstance(new_state, dict):
                new_state = {**new_state, "problem_text": problem_text}

            new_status = (
                status
                if status is not None
                else (new_state.get("status") if isinstance(new_state, dict) else None)
                or existing["status"]
            )
            new_stage = (
                current_stage
                if current_stage is not None
                else (new_state.get("current_stage") if isinstance(new_state, dict) else None)
                or existing["current_stage"]
            )
            new_mode = (
                execution_mode
                if execution_mode is not None
                else (new_state.get("execution_mode") if isinstance(new_state, dict) else None)
                or existing["execution_mode"]
            )
            new_review = (
                needs_review
                if needs_review is not None
                else bool(
                    new_state.get("needs_review")
                    if isinstance(new_state, dict)
                    else existing["needs_review"]
                )
            )
            new_title = title.strip()[:80] if title and title.strip() else existing["title"]
            if (
                title is None
                and existing["title"] == "未命名建模会话"
                and new_problem.strip()
            ):
                new_title = _derive_title(new_problem)

            new_logs = existing["logs"] if logs is None else [
                sanitize_log_line(x) for x in logs[-_MAX_LOGS:]
            ]
            new_meta = (
                existing["llm_meta"]
                if llm_meta is None
                else (mask_llm_config(llm_meta) or {})
            )
            now = _now_iso()

            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE sessions
                    SET title = ?, problem_text = ?, status = ?, current_stage = ?,
                        execution_mode = ?, needs_review = ?, state_json = ?,
                        logs_json = ?, llm_meta_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_title,
                        new_problem,
                        new_status,
                        new_stage,
                        new_mode,
                        1 if new_review else 0,
                        _json_dumps(new_state),
                        _json_dumps(new_logs),
                        _json_dumps(new_meta),
                        now,
                        session_id,
                    ),
                )
                conn.commit()
            return self.get_session(session_id)

    def append_log(self, session_id: str, line: str) -> None:
        cleaned = sanitize_log_line(line)
        if not cleaned:
            return
        with self._lock:
            existing = self.get_session(session_id)
            if not existing:
                return
            logs = list(existing["logs"])
            logs.append(cleaned)
            logs = logs[-_MAX_LOGS:]
            with self._connect() as conn:
                conn.execute(
                    "UPDATE sessions SET logs_json = ?, updated_at = ? WHERE id = ?",
                    (_json_dumps(logs), _now_iso(), session_id),
                )
                conn.commit()

    def clone_session(
        self, session_id: str, title: str | None = None
    ) -> dict[str, Any] | None:
        """Clone an existing session for side-by-side modeling strategy comparison."""
        with self._lock:
            orig = self.get_session(session_id)
            if not orig:
                return None

            new_id = uuid.uuid4().hex[:12]
            cloned_state = json.loads(_json_dumps(orig["state"]))
            cloned_state["session_id"] = new_id
            if cloned_state.get("status") == "running":
                cloned_state["status"] = "paused"

            # Copy staged input files if present
            src_inputs = get_session_inputs_dir(session_id)
            if src_inputs.exists():
                dst_inputs = get_session_inputs_dir(new_id)
                new_paths: list[str] = []
                for item in sorted(src_inputs.iterdir()):
                    if item.is_file():
                        target = dst_inputs / item.name
                        shutil.copy2(item, target)
                        new_paths.append(str(target))
                if new_paths:
                    cloned_state["data_files"] = new_paths

            clone_title = title.strip()[:80] if title and title.strip() else f"{orig['title']} (方案对比)"
            now = _now_iso()
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        id, title, problem_text, preset_id, status, current_stage,
                        execution_mode, needs_review, state_json, logs_json,
                        llm_meta_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id,
                        clone_title,
                        orig["problem_text"],
                        orig["preset_id"],
                        cloned_state.get("status", "idle"),
                        cloned_state.get("current_stage", "init"),
                        orig["execution_mode"],
                        1 if cloned_state.get("needs_review") else 0,
                        _json_dumps(cloned_state),
                        "[]",
                        _json_dumps(orig["llm_meta"]),
                        now,
                        now,
                    ),
                )
                conn.commit()
            return self.get_session(new_id)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
                conn.commit()
                deleted = cur.rowcount > 0
            if deleted:
                session_dir = Path(config.TMP_DIR) / f"session_{session_id}"
                if session_dir.exists():
                    shutil.rmtree(session_dir, ignore_errors=True)
            return deleted
