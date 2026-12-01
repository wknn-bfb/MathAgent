"""
api/main.py — FastAPI service for MathAgent Web Console.

Exposes:
  - Health & built-in CUMCM presets
  - Runtime BYOK LLM + Tavily connection test
  - SQLite-backed session CRUD + cloning + file uploads (PDF/CSV/XLSX/JSON/MAT/TXT)
  - Background pipeline run / step-by-step resume / cancel + SSE event streaming
  - Manuscript section editing + multi-format deliverable bundle (.zip) export/download
"""
from __future__ import annotations

import json
import os
import queue
import re
from pathlib import Path
from typing import Any

# Ensure local requests never go through HTTP(S)_PROXY
for _k in ("NO_PROXY", "no_proxy"):
    _cur = os.environ.get(_k, "")
    _items = [x.strip() for x in _cur.split(",") if x.strip()]
    for _host in ("127.0.0.1", "localhost", "::1"):
        if _host not in _items:
            _items.append(_host)
    os.environ[_k] = ",".join(_items)

from fastapi import FastAPI, File, Form, HTTPException, Header, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

import config
from api.demo_snapshots import instantiate_demo_session, list_demos
from api.presets import get_preset, list_presets, materialize_preset_files
from api.runner import SessionRunManager
from api.store import SessionStore
from utils.data_loader import (
    build_data_context,
    extract_text_from_pdf,
    get_session_inputs_dir,
)
from utils.exporter import build_markdown_document, export_deliverable_bundle
from utils.llm_factory import test_llm_connection


# ── Pydantic Request Models ──────────────────────────────────────────────────

class ConfigTestRequest(BaseModel):
    agent: str = "analyst"
    provider: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    tavily_api_key: str | None = None
    verify_tavily: bool = False
    config_payload: dict[str, Any] | None = Field(default=None, alias="config")

    model_config = {"populate_by_name": True}


class CreateSessionRequest(BaseModel):
    title: str | None = None
    problem_text: str = ""
    preset_id: str = ""
    execution_mode: str = "auto"
    contest_mode: str = "cumcm"


class UpdateSessionRequest(BaseModel):
    title: str | None = None
    problem_text: str | None = None
    execution_mode: str | None = None
    contest_mode: str | None = None
    override_state: dict[str, Any] | None = None


class CloneSessionRequest(BaseModel):
    title: str | None = None


class RunPipelineRequest(BaseModel):
    problem_text: str | None = None
    execution_mode: str = "auto"
    contest_mode: str | None = None
    llm_config: dict[str, Any] | None = None
    human_feedback: dict[str, Any] | None = None
    override_state: dict[str, Any] | None = None


class ResumePipelineRequest(BaseModel):
    target_stage: str | None = None
    problem_text: str | None = None
    execution_mode: str | None = None
    contest_mode: str | None = None
    llm_config: dict[str, Any] | None = None
    human_feedback: dict[str, Any] | None = None
    override_state: dict[str, Any] | None = None


class ManuscriptUpdateRequest(BaseModel):
    abstract: str | None = None
    problem_restatement: str | None = None
    assumptions_section: str | None = None
    notations_table: str | None = None
    model_formulation: str | None = None
    result_analysis: str | None = None


class CoderExecuteRequest(BaseModel):
    sub_q: int = Field(ge=1)
    code: str


# ── State Merge Helpers ──────────────────────────────────────────────────────

def _merge_override_state(base_state: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    """Deep-merge UI edits into GraphState without clobbering sibling keys."""
    if not override or not isinstance(override, dict):
        return base_state

    merged = dict(base_state)
    for key, val in override.items():
        if key in ("analyst_result", "modeler_result", "coder_result", "writer_result") and isinstance(val, dict):
            cur_agent = dict(merged.get(key) or {})
            if "output" in val and isinstance(val["output"], dict):
                cur_out = dict(cur_agent.get("output") or {})
                cur_out.update(val["output"])
                cur_agent["output"] = cur_out
            for sub_k, sub_v in val.items():
                if sub_k != "output":
                    cur_agent[sub_k] = sub_v
            merged[key] = cur_agent
        elif key == "human_feedback" and isinstance(val, dict):
            cur_fb = dict(merged.get("human_feedback") or {})
            cur_fb.update(val)
            merged["human_feedback"] = cur_fb
        else:
            merged[key] = val
    return merged


def _safe_filename(name: str) -> str:
    base = Path(name or "upload.bin").name
    cleaned = re.sub(r"[\\/:*?\"<>|]+", "_", base).strip()
    return cleaned or "upload.bin"


def _apply_preset_to_new_session(store: SessionStore, preset_id: str, title: str | None = None, execution_mode: str = "auto") -> dict[str, Any]:
    preset = get_preset(preset_id)
    if not preset:
        raise HTTPException(status_code=404, detail=f"未找到预设题目：{preset_id}")

    session = store.create_session(
        title=title or preset["title"],
        problem_text=preset["problem_text"],
        preset_id=preset_id,
        execution_mode=execution_mode,
    )
    sid = session["id"]
    ctx_info = materialize_preset_files(preset_id, sid)
    if ctx_info.get("staged_files"):
        st = dict(session["state"])
        st["data_files"] = ctx_info["staged_files"]
        st["data_context"] = ctx_info["summary"]
        session = store.update_session(sid, state=st) or session
    return session


# ── FastAPI Application Factory ──────────────────────────────────────────────

def create_app(
    store: SessionStore | None = None,
    run_manager: SessionRunManager | None = None,
    export_root: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="MathAgent API",
        description="Multi-Agent Mathematical Modeling Console Backend",
        version="2.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    session_store = store or SessionStore()
    manager = run_manager or SessionRunManager()

    def _get_session_export_dir(session_id: str) -> Path:
        if export_root:
            return Path(export_root) / f"session_{session_id}"
        return Path(config.TMP_DIR) / f"session_{session_id}" / "exports"

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": "2.0.0"}

    # ── Presets ──────────────────────────────────────────────────────────────

    @app.get("/api/presets")
    def api_list_presets() -> dict[str, Any]:
        return {"presets": list_presets()}

    @app.post("/api/presets/{preset_id}/session")
    def api_create_session_from_preset(
        preset_id: str,
        req: CloneSessionRequest | None = None,
    ) -> dict[str, Any]:
        session = _apply_preset_to_new_session(
            session_store,
            preset_id,
            title=req.title if req else None,
        )
        return {"session": session}

    # ── Zero-Config Showcase Demos ───────────────────────────────────────────

    @app.get("/api/demos")
    def api_list_demos() -> dict[str, Any]:
        return {"demos": list_demos()}

    @app.post("/api/demos/{demo_key}/session")
    def api_create_session_from_demo(demo_key: str) -> dict[str, Any]:
        session = instantiate_demo_session(session_store, demo_key)
        if not session:
            raise HTTPException(status_code=404, detail=f"未找到示范快照：{demo_key}")
        return {"session": session}

    # ── BYOK Config Test ─────────────────────────────────────────────────────

    @app.post("/api/config/test")
    def api_test_config(req: ConfigTestRequest) -> dict[str, Any]:
        cfg = dict(req.config_payload or {})
        for field in ("provider", "base_url", "api_key", "model"):
            val = getattr(req, field)
            if val is not None and val != "":
                cfg[field] = val

        result = test_llm_connection(cfg, agent_name=req.agent)
        norm_message = (
            result.get("message")
            or (result.get("error") if not result.get("ok") else "")
            or ("连接成功" if result.get("ok") else "连接失败")
        )
        norm_multimodal = bool(result.get("multimodal", result.get("is_multimodal", False)))
        norm_resolved = result.get("resolved") or {
            "provider": result.get("provider", ""),
            "model": result.get("model", ""),
        }

        tavily_key = (req.tavily_api_key or "").strip()
        tavily_status: dict[str, Any] = {
            "configured": bool(tavily_key or os.getenv("TAVILY_API_KEY")),
            "ok": None,
            "message": "未填写 Tavily API Key（将使用本地 RAG 检索）"
            if not (tavily_key or os.getenv("TAVILY_API_KEY"))
            else "Tavily API Key 已配置",
        }
        if req.verify_tavily and tavily_key:
            try:
                from tavily import TavilyClient  # type: ignore

                client = TavilyClient(api_key=tavily_key)
                client.search("mathematical optimization", max_results=1)
                tavily_status["ok"] = True
                tavily_status["message"] = "Tavily 联网检索验证通过"
            except Exception as exc:
                tavily_status["ok"] = False
                tavily_status["message"] = f"Tavily 验证失败：{exc}"

        return {
            **result,
            "message": norm_message,
            "multimodal": norm_multimodal,
            "resolved": norm_resolved,
            "tavily": tavily_status,
        }

    # ── Sessions CRUD ────────────────────────────────────────────────────────

    @app.get("/api/sessions")
    def api_list_sessions(limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
        return {"sessions": session_store.list_sessions(limit=limit)}

    @app.post("/api/sessions")
    def api_create_session(req: CreateSessionRequest) -> dict[str, Any]:
        c_mode = req.contest_mode if req.contest_mode in ("cumcm", "mcm") else "cumcm"
        if req.preset_id and not req.problem_text.strip():
            session = _apply_preset_to_new_session(
                session_store,
                req.preset_id,
                title=req.title,
                execution_mode=req.execution_mode,
            )
            st = {**session["state"], "contest_mode": c_mode}
            session = session_store.update_session(session["id"], state=st) or session
        else:
            session = session_store.create_session(
                title=req.title,
                problem_text=req.problem_text,
                preset_id=req.preset_id,
                execution_mode=req.execution_mode,
                initial_state={"contest_mode": c_mode},
            )
            if req.preset_id:
                ctx_info = materialize_preset_files(req.preset_id, session["id"])
                if ctx_info.get("staged_files"):
                    st = dict(session["state"])
                    st["data_files"] = ctx_info["staged_files"]
                    st["data_context"] = ctx_info["summary"]
                    session = session_store.update_session(session["id"], state=st) or session
        return {"session": session}

    @app.get("/api/sessions/{session_id}")
    def api_get_session(session_id: str) -> dict[str, Any]:
        session = session_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
        return {
            "session": session,
            "active": manager.is_running(session_id),
        }

    @app.patch("/api/sessions/{session_id}")
    def api_update_session(session_id: str, req: UpdateSessionRequest) -> dict[str, Any]:
        existing = session_store.get_session(session_id)
        if not existing:
            raise HTTPException(status_code=404, detail="会话不存在")

        new_state = _merge_override_state(existing["state"], req.override_state)
        if req.execution_mode in ("auto", "step_by_step"):
            new_state["execution_mode"] = req.execution_mode
        if req.contest_mode in ("cumcm", "mcm"):
            new_state["contest_mode"] = req.contest_mode

        updated = session_store.update_session(
            session_id,
            title=req.title,
            problem_text=req.problem_text,
            execution_mode=req.execution_mode,
            state=new_state,
        )
        return {"session": updated}

    @app.delete("/api/sessions/{session_id}")
    def api_delete_session(session_id: str) -> dict[str, Any]:
        manager.cancel(session_id, store=session_store)
        deleted = session_store.delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return {"ok": True}

    @app.post("/api/sessions/{session_id}/clone")
    def api_clone_session(
        session_id: str,
        req: CloneSessionRequest | None = None,
    ) -> dict[str, Any]:
        cloned = session_store.clone_session(
            session_id, title=req.title if req else None
        )
        if not cloned:
            raise HTTPException(status_code=404, detail="原会话不存在")
        return {"session": cloned}

    # ── File Upload (PDF + Tabular/Scientific Data) ──────────────────────────

    @app.post("/api/sessions/{session_id}/upload")
    async def api_upload_files(
        session_id: str,
        files: list[UploadFile] = File(...),
        append_pdf_to_problem: bool = Form(True),
    ) -> dict[str, Any]:
        session = session_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")

        inputs_dir = get_session_inputs_dir(session_id)
        saved_paths: list[Path] = []
        extracted_pdfs: list[dict[str, Any]] = []

        for uf in files:
            fname = _safe_filename(uf.filename or "attachment")
            dest = inputs_dir / fname
            content = await uf.read()
            dest.write_bytes(content)
            saved_paths.append(dest)

            if dest.suffix.lower() == ".pdf":
                pdf_text = extract_text_from_pdf(str(dest))
                extracted_pdfs.append(
                    {
                        "filename": fname,
                        "text": pdf_text,
                        "chars": len(pdf_text),
                    }
                )

        # Re-scan all non-PDF files currently in inputs_dir so cumulative uploads stay visible
        all_non_pdf = [
            str(p)
            for p in sorted(inputs_dir.iterdir())
            if p.is_file() and p.suffix.lower() != ".pdf"
        ]
        data_info = (
            build_data_context(all_non_pdf, session_id=session_id)
            if all_non_pdf
            else {"staged_files": [], "filenames": [], "summary": ""}
        )

        st = dict(session["state"])
        st["data_files"] = data_info.get("staged_files", [])
        summary_parts = []
        if data_info.get("summary"):
            summary_parts.append(data_info["summary"])
        for pdf in extracted_pdfs:
            preview = pdf["text"][:400].replace("\n", " ")
            summary_parts.append(
                f"PDF 文件：{pdf['filename']}（提取 {pdf['chars']} 字符）\n  内容摘录：{preview}"
            )
        st["data_context"] = "\n\n".join(summary_parts)

        new_problem_text = session["problem_text"]
        if append_pdf_to_problem and extracted_pdfs:
            additions = [
                f"\n\n[来自附件 {p['filename']} 的题目文本]\n{p['text']}"
                for p in extracted_pdfs
                if p["text"] and not p["text"].startswith("（")
            ]
            if additions:
                base = new_problem_text.strip()
                new_problem_text = (base + "".join(additions)).strip()

        updated = session_store.update_session(
            session_id,
            problem_text=new_problem_text,
            state=st,
        )
        return {
            "session": updated,
            "uploaded": [p.name for p in saved_paths],
            "extracted_pdfs": extracted_pdfs,
            "data_context": st.get("data_context", ""),
        }

    # ── Pipeline Run / Resume / Cancel / SSE Events ──────────────────────────

    @app.post("/api/sessions/{session_id}/run")
    def api_run_pipeline(session_id: str, req: RunPipelineRequest) -> dict[str, Any]:
        session = session_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
        if manager.is_running(session_id):
            raise HTTPException(status_code=409, detail="该会话已有任务正在运行")

        problem_text = (
            req.problem_text
            if req.problem_text is not None
            else session["problem_text"]
        )
        if not problem_text.strip():
            raise HTTPException(status_code=400, detail="题干内容不能为空")

        mode = req.execution_mode if req.execution_mode in ("auto", "step_by_step") else "auto"
        base_state = dict(session["state"])
        base_state = _merge_override_state(base_state, req.override_state)
        c_mode = (
            req.contest_mode
            if req.contest_mode in ("cumcm", "mcm")
            else (base_state.get("contest_mode") or "cumcm")
        )

        # Fresh run clears previous stage outputs while retaining uploaded data files
        initial_state = {
            "problem_text": problem_text,
            "data_files": base_state.get("data_files") or [],
            "data_context": base_state.get("data_context") or "",
            "session_id": session_id,
            "contest_mode": c_mode,
            "execution_mode": mode,
            "status": "running",
            "current_stage": "init",
            "human_feedback": req.human_feedback or {},
            "analyst_result": {},
            "modeler_result": {},
            "coder_result": {},
            "writer_result": {},
            "error_log": [],
            "needs_review": False,
            "metrics": {},
        }
        session_store.update_session(session_id, logs=[])

        try:
            manager.start(
                session_id,
                store=session_store,
                problem_text=problem_text,
                initial_state=initial_state,
                human_feedback=req.human_feedback or {},
                data_files=initial_state["data_files"],
                llm_config=req.llm_config,
                execution_mode=mode,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {"ok": True, "session_id": session_id, "status": "running"}

    @app.post("/api/sessions/{session_id}/resume")
    def api_resume_pipeline(session_id: str, req: ResumePipelineRequest) -> dict[str, Any]:
        session = session_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
        if manager.is_running(session_id):
            raise HTTPException(status_code=409, detail="该会话已有任务正在运行")

        problem_text = (
            req.problem_text
            if req.problem_text is not None
            else session["problem_text"]
        )
        base_state = _merge_override_state(dict(session["state"]), req.override_state)

        target_stage = req.target_stage or base_state.get("current_stage") or "init"
        if target_stage == "auto_next":
            target_stage = base_state.get("current_stage") or "init"
        valid_stages = ("init", "analyst_done", "modeler_done", "coder_done")
        if target_stage not in valid_stages:
            raise HTTPException(
                status_code=400,
                detail=f"当前阶段 {target_stage} 已是终点或不支持断点续跑，请重新运行或指定重跑阶段。",
            )

        mode = (
            req.execution_mode
            if req.execution_mode in ("auto", "step_by_step")
            else session["execution_mode"]
        )
        feedback = dict(base_state.get("human_feedback") or {})
        if req.human_feedback:
            feedback.update(req.human_feedback)

        base_state["problem_text"] = problem_text
        base_state["current_stage"] = target_stage
        base_state["execution_mode"] = mode
        if req.contest_mode in ("cumcm", "mcm"):
            base_state["contest_mode"] = req.contest_mode
        base_state["human_feedback"] = feedback
        base_state["status"] = "running"

        try:
            manager.start(
                session_id,
                store=session_store,
                problem_text=problem_text,
                initial_state=base_state,
                human_feedback=feedback,
                data_files=base_state.get("data_files") or [],
                llm_config=req.llm_config,
                execution_mode=mode,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            "ok": True,
            "session_id": session_id,
            "target_stage": target_stage,
            "status": "running",
        }

    @app.post("/api/sessions/{session_id}/cancel")
    def api_cancel_pipeline(session_id: str) -> dict[str, Any]:
        session = session_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
        cancelled = manager.cancel(session_id, store=session_store)
        return {"ok": True, "cancelled": cancelled}

    @app.get("/api/sessions/{session_id}/events")
    def api_session_events(
        session_id: str,
        after_seq: int = Query(0, ge=0),
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    ):
        session = session_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")

        eff_after = after_seq
        if last_event_id and str(last_event_id).isdigit():
            eff_after = max(eff_after, int(last_event_id))

        def _format_sse(ev_id: int | str, event_name: str, data: dict[str, Any]) -> str:
            payload = json.dumps(data, ensure_ascii=False, default=str)
            return f"id: {ev_id}\nevent: {event_name}\ndata: {payload}\n\n"

        def _event_stream():
            handle = manager.get_handle(session_id)
            if handle is None:
                # Emit current snapshot and close when no active run exists
                latest = session_store.get_session(session_id) or session
                yield _format_sse(
                    0,
                    "snapshot",
                    {
                        "state": latest["state"],
                        "logs": latest["logs"],
                        "status": latest["status"],
                        "current_stage": latest["current_stage"],
                    },
                )
                yield _format_sse(
                    0,
                    "done",
                    {
                        "status": latest["status"],
                        "current_stage": latest["current_stage"],
                    },
                )
                return

            backlog, sub_q, finished = handle.subscribe(after_seq=eff_after)
            try:
                for ev in backlog:
                    yield _format_sse(ev["id"], ev["event"], ev["data"])
                    if ev["event"] == "done":
                        return

                if finished or sub_q is None:
                    return

                while True:
                    try:
                        ev = sub_q.get(timeout=10.0)
                        yield _format_sse(ev["id"], ev["event"], ev["data"])
                        if ev["event"] == "done":
                            return
                    except queue.Empty:
                        yield ": keepalive\n\n"
                        if handle.finished:
                            return
            finally:
                handle.unsubscribe(sub_q)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ── Coder Direct Sandbox Execution (No LLM) ──────────────────────────────

    @app.post("/api/sessions/{session_id}/coder/execute")
    def api_execute_coder_code(
        session_id: str, req: CoderExecuteRequest
    ) -> dict[str, Any]:
        session = session_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")
        if manager.is_running(session_id):
            raise HTTPException(status_code=409, detail="任务正在运行中，请先等待完成或中止")

        from agents.coder import execute_custom_subquestion_code

        st = dict(session["state"])
        coder_res = dict(st.get("coder_result") or {})
        c_out = dict(coder_res.get("output") or {})
        sub_results = list(c_out.get("sub_results") or [])

        idx = next(
            (i for i, item in enumerate(sub_results) if isinstance(item, dict) and item.get("sub_q") == req.sub_q),
            None,
        )
        if idx is None:
            raise HTTPException(status_code=404, detail=f"未找到小问 {req.sub_q}")

        prev_item = dict(sub_results[idx])
        has_data = bool(st.get("data_files"))
        updated_sub = execute_custom_subquestion_code(
            session_id=session_id,
            sub_q=req.sub_q,
            full_code=req.code,
            objective=prev_item.get("objective", ""),
            existing_sub=prev_item,
            has_data=has_data,
        )
        sub_results[idx] = updated_sub

        # Re-aggregate numerical_results, plots and needs_review cleanly
        num_results = dict(c_out.get("numerical_results") or {})
        num_results[f"q{req.sub_q}"] = {
            "objective": updated_sub.get("objective", "")[:60],
            "result": updated_sub.get("numerical_results", {}),
            "stdout": (updated_sub.get("output") or "")[:300],
        }
        plots = [
            s["image_base64"]
            for s in sub_results
            if isinstance(s, dict) and s.get("image_base64")
        ]
        if not plots and c_out.get("plots") and not updated_sub.get("image_base64"):
            plots = list(c_out.get("plots") or [])

        c_out["sub_results"] = sub_results
        c_out["numerical_results"] = num_results
        if plots:
            c_out["plots"] = plots
            c_out["image_base64"] = plots[0]
        if updated_sub.get("plot_description"):
            c_out["plot_description"] = updated_sub["plot_description"]
        c_out["needs_review"] = any(
            isinstance(s, dict) and not s.get("verified", s.get("success", False))
            for s in sub_results
        )

        coder_res["agent"] = coder_res.get("agent", "Coder")
        coder_res["stage"] = coder_res.get("stage", "code_execution")
        coder_res["output"] = c_out
        coder_res["session_id"] = session_id
        st["coder_result"] = coder_res
        st["needs_review"] = bool(c_out["needs_review"])

        session_store.append_log(
            session_id,
            f"[Coder] [小问 {req.sub_q}] 本地代码微调沙箱重跑{'通过' if updated_sub.get('verified') else '完成（需复核）'}",
        )
        updated = session_store.update_session(
            session_id,
            state=st,
            needs_review=st["needs_review"],
        )
        return {"session": updated, "sub_result": updated_sub}

    # ── Manuscript Edit & Deliverable Bundle Export ──────────────────────────

    @app.patch("/api/sessions/{session_id}/manuscript")
    def api_update_manuscript(
        session_id: str, req: ManuscriptUpdateRequest
    ) -> dict[str, Any]:
        session = session_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")

        st = dict(session["state"])
        writer_res = dict(st.get("writer_result") or {})
        w_out = dict(writer_res.get("output") or {})

        for field in (
            "abstract",
            "problem_restatement",
            "assumptions_section",
            "notations_table",
            "model_formulation",
            "result_analysis",
        ):
            val = getattr(req, field)
            if val is not None:
                w_out[field] = val

        writer_res["agent"] = writer_res.get("agent", "Writer")
        writer_res["stage"] = writer_res.get("stage", "paper_generation")
        writer_res["output"] = w_out
        st["writer_result"] = writer_res

        updated = session_store.update_session(session_id, state=st)
        return {
            "session": updated,
            "full_markdown": build_markdown_document(updated["state"] if updated else st),
        }

    @app.post("/api/sessions/{session_id}/export")
    def api_export_bundle(session_id: str) -> dict[str, Any]:
        session = session_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")

        st = dict(session["state"])
        if not (st.get("writer_result") or {}).get("output"):
            raise HTTPException(status_code=400, detail="尚未生成论文内容，请先完成写作阶段")

        exp_dir = _get_session_export_dir(session_id)
        zip_path = Path(export_deliverable_bundle(st, export_dir=exp_dir))
        filename = zip_path.name
        st["last_export_filename"] = filename
        session_store.update_session(session_id, state=st)

        return {
            "filename": filename,
            "download_url": f"/api/sessions/{session_id}/download/{filename}",
        }

    @app.get("/api/sessions/{session_id}/download/{filename}")
    def api_download_export(session_id: str, filename: str):
        session = session_store.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="会话不存在")

        safe_name = Path(filename).name
        if safe_name != filename or not safe_name.endswith(".zip"):
            raise HTTPException(status_code=400, detail="非法导出文件名")

        target = _get_session_export_dir(session_id) / safe_name
        if not target.is_file():
            raise HTTPException(status_code=404, detail="导出文件不存在")

        return FileResponse(
            path=str(target),
            media_type="application/zip",
            filename=safe_name,
        )

    return app


app = create_app()
