"""
api/runner.py — Background execution manager & SSE event broadcaster.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from api.store import SessionStore, sanitize_log_line
from graph.pipeline import run_pipeline_live


@dataclass
class _RunHandle:
    session_id: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    subscribers: list[queue.Queue] = field(default_factory=list)
    finished: bool = False
    detached: bool = False
    cancel_timer: threading.Timer | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def publish(self, event_type: str, payload: dict[str, Any], *, force: bool = False) -> None:
        with self.lock:
            if self.finished or (self.detached and not force):
                return
            seq = len(self.history) + 1
            item = {
                "id": seq,
                "event": event_type,
                "data": {**payload, "seq": seq, "ts": time.time()},
            }
            self.history.append(item)
            if len(self.history) > 600:
                self.history = self.history[-500:]
            for q in list(self.subscribers):
                try:
                    q.put_nowait(item)
                except queue.Full:
                    pass

    def subscribe(self, after_seq: int = 0) -> tuple[list[dict[str, Any]], queue.Queue | None, bool]:
        q: queue.Queue = queue.Queue(maxsize=500)
        with self.lock:
            backlog = [ev for ev in self.history if ev["id"] > after_seq]
            if self.finished:
                return backlog, None, True
            self.subscribers.append(q)
            return backlog, q, False

    def unsubscribe(self, q: queue.Queue | None) -> None:
        if q is None:
            return
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)


class SessionRunManager:
    """Manages one background pipeline worker per session and streams events."""

    def __init__(self, cancel_detach_seconds: float = 1.5) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, _RunHandle] = {}
        self._cancel_detach_seconds = cancel_detach_seconds

    def is_running(self, session_id: str) -> bool:
        with self._lock:
            handle = self._runs.get(session_id)
            return bool(handle and not handle.finished and not handle.detached)

    def get_handle(self, session_id: str) -> _RunHandle | None:
        with self._lock:
            return self._runs.get(session_id)

    def cancel(self, session_id: str, store: SessionStore | None = None) -> bool:
        with self._lock:
            handle = self._runs.get(session_id)
            if not handle or handle.finished or handle.detached:
                return False
            handle.cancel_event.set()
            handle.publish("log", {"line": "⚠️ 收到中止指令，正在安全停止当前阶段..."})

            if handle.cancel_timer is None:
                def _force_detach() -> None:
                    with handle.lock:
                        if handle.finished or handle.detached:
                            return
                        handle.detached = True

                    cancel_msg = "⚠️ 用户已安全中止任务（后台阻塞调用已解除挂载）"
                    if store is not None:
                        cur = store.get_session(session_id)
                        cur_state = dict((cur or {}).get("state") or {})
                        cur_state["status"] = "cancelled"
                        store.append_log(session_id, cancel_msg)
                        store.update_session(session_id, state=cur_state, status="cancelled")
                        handle.publish(
                            "cancelled",
                            {
                                "message": cancel_msg,
                                "state": cur_state,
                                "current_stage": cur_state.get("current_stage", "init"),
                            },
                            force=True,
                        )
                    else:
                        handle.publish("cancelled", {"message": cancel_msg}, force=True)

                    handle.publish("done", {"status": "cancelled"}, force=True)
                    with handle.lock:
                        handle.finished = True

                timer = threading.Timer(self._cancel_detach_seconds, _force_detach)
                timer.daemon = True
                handle.cancel_timer = timer
                timer.start()

            return True

    def start(
        self,
        session_id: str,
        *,
        store: SessionStore,
        problem_text: str,
        initial_state: dict[str, Any] | None = None,
        human_feedback: dict[str, Any] | None = None,
        data_files: list[str] | None = None,
        llm_config: dict[str, Any] | None = None,
        execution_mode: str = "auto",
    ) -> _RunHandle:
        with self._lock:
            existing = self._runs.get(session_id)
            if existing and not existing.finished and not existing.detached:
                raise RuntimeError(f"会话 {session_id} 正在执行中，请先等待完成或中止后再试。")

            handle = _RunHandle(session_id=session_id)
            self._runs[session_id] = handle

        eff_initial = dict(initial_state or {})
        eff_initial["session_id"] = session_id
        eff_initial["execution_mode"] = execution_mode
        eff_initial["status"] = "running"

        store.update_session(
            session_id,
            problem_text=problem_text,
            status="running",
            execution_mode=execution_mode,
            state=eff_initial,
            llm_meta=llm_config,
        )

        def _is_abandoned() -> bool:
            with handle.lock:
                return handle.detached

        def _worker() -> None:
            latest_state: dict[str, Any] = dict(eff_initial)
            final_status = "completed"
            try:
                for ev_type, payload, st in run_pipeline_live(
                    problem_text=problem_text,
                    human_feedback=human_feedback,
                    initial_state=eff_initial,
                    data_files=data_files,
                    llm_config=llm_config,
                    execution_mode=execution_mode,
                    cancel_event=handle.cancel_event,
                ):
                    if _is_abandoned():
                        return
                    if isinstance(st, dict) and st:
                        latest_state = st

                    if ev_type == "log":
                        line = sanitize_log_line(str(payload))
                        if line and not _is_abandoned():
                            store.append_log(session_id, line)
                            handle.publish("log", {"line": line})
                    elif ev_type == "state":
                        if not _is_abandoned():
                            store.update_session(session_id, state=latest_state)
                            handle.publish(
                                "state",
                                {
                                    "state": latest_state,
                                    "status": latest_state.get("status", "running"),
                                    "current_stage": latest_state.get("current_stage", "init"),
                                    "metrics": latest_state.get("metrics", {}),
                                },
                            )
                    elif ev_type == "paused":
                        final_status = "paused"
                        latest_state["status"] = "paused"
                        if not _is_abandoned():
                            store.update_session(session_id, state=latest_state, status="paused")
                            handle.publish(
                                "paused",
                                {
                                    "stage": str(payload),
                                    "state": latest_state,
                                    "current_stage": latest_state.get("current_stage", "init"),
                                    "metrics": latest_state.get("metrics", {}),
                                },
                            )
                    elif ev_type == "cancelled":
                        final_status = "cancelled"
                        latest_state["status"] = "cancelled"
                        msg = sanitize_log_line(str(payload))
                        if not _is_abandoned():
                            store.append_log(session_id, msg)
                            store.update_session(session_id, state=latest_state, status="cancelled")
                            handle.publish(
                                "cancelled",
                                {
                                    "message": msg,
                                    "state": latest_state,
                                    "current_stage": latest_state.get("current_stage", "init"),
                                },
                            )
                        break
                    elif ev_type == "error":
                        final_status = "error"
                        msg = sanitize_log_line(str(payload))
                        if not _is_abandoned():
                            store.append_log(session_id, f"❌ 执行异常：\n{msg}")
                            latest_state["status"] = "error"
                            store.update_session(session_id, state=latest_state, status="error")
                            handle.publish(
                                "error",
                                {"message": msg, "state": latest_state},
                            )

                if _is_abandoned():
                    return

                st_status = latest_state.get("status")
                if final_status not in ("paused", "cancelled", "error"):
                    if st_status in ("paused", "cancelled", "error"):
                        final_status = st_status
                    elif latest_state.get("current_stage") == "writer_done" or st_status == "completed":
                        final_status = "completed"
                        latest_state["status"] = "completed"
                        store.update_session(session_id, state=latest_state, status="completed")
                    elif handle.cancel_event.is_set():
                        final_status = "cancelled"
                        latest_state["status"] = "cancelled"
                        store.update_session(session_id, state=latest_state, status="cancelled")
            except Exception as exc:
                if _is_abandoned():
                    return
                final_status = "error"
                err_msg = sanitize_log_line(f"Pipeline 后台线程异常: {exc}")
                store.append_log(session_id, err_msg)
                latest_state["status"] = "error"
                store.update_session(session_id, state=latest_state, status="error")
                handle.publish("error", {"message": err_msg, "state": latest_state})
            finally:
                if handle.cancel_timer is not None:
                    handle.cancel_timer.cancel()
                if not _is_abandoned():
                    handle.publish(
                        "done",
                        {
                            "status": final_status,
                            "current_stage": latest_state.get("current_stage", "init"),
                            "metrics": latest_state.get("metrics", {}),
                        },
                    )
                    with handle.lock:
                        handle.finished = True

        t = threading.Thread(target=_worker, name=f"mathagent-run-{session_id}", daemon=True)
        handle.thread = t
        t.start()
        return handle

    def wait_for(self, session_id: str, timeout: float = 10.0) -> None:
        """Helper used by tests to join the background worker cleanly."""
        with self._lock:
            handle = self._runs.get(session_id)
        if handle and handle.thread:
            handle.thread.join(timeout=timeout)
