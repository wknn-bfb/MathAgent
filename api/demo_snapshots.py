"""
api/demo_snapshots.py — Pre-computed Showcase Demo snapshots (CUMCM & MCM/ICM).
Allows zero-API-key inspection, chart/code exploration, manuscript editing, and export.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from api.store import SessionStore

_ROOT = Path(__file__).resolve().parent.parent
_DEMO_CANDIDATES = (
    Path(__file__).resolve().parent / "demo_sessions.json",
    _ROOT / "frontend" / "src" / "data" / "demo_sessions.json",
)


def _load_raw_demos() -> list[dict[str, Any]]:
    for cand in _DEMO_CANDIDATES:
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))
    return []


def list_demos() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for d in _load_raw_demos():
        st = d.get("state") or {}
        m_out = (st.get("modeler_result") or {}).get("output", {})
        models = [m.get("name", "") for m in (m_out.get("recommended_models") or []) if m.get("name")]
        items.append(
            {
                "demo_key": d["demo_key"],
                "title": d["title"],
                "contest_mode": st.get("contest_mode", "cumcm"),
                "models": models,
                "problem_preview": (d.get("problem_text") or "")[:90],
            }
        )
    return items


def instantiate_demo_session(store: SessionStore, demo_key: str) -> dict[str, Any] | None:
    match = next((d for d in _load_raw_demos() if d.get("demo_key") == demo_key), None)
    if not match:
        return None

    state_copy = copy.deepcopy(match["state"])
    session = store.create_session(
        title=match["title"],
        problem_text=match.get("problem_text", ""),
        preset_id=match.get("preset_id", demo_key),
        execution_mode=match.get("execution_mode", "auto"),
        initial_state=state_copy,
    )
    sid = session["id"]
    state_copy["session_id"] = sid
    updated = store.update_session(
        sid,
        status="completed",
        current_stage="writer_done",
        needs_review=False,
        state=state_copy,
        logs=list(match.get("logs") or []),
    )
    return updated or session
