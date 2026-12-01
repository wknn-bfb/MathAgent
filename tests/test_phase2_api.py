"""
Phase 2 API & SQLite session store tests.
Tests presets, session CRUD + clone, CSV/PDF upload, BYOK config test,
step-by-step run/resume/cancel + SSE stream, manuscript edit, and zip export.
"""
from __future__ import annotations

import base64
import io
import json
import shutil
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import config
from api.main import create_app
from api.runner import SessionRunManager
from api.store import SessionStore, sanitize_log_line

_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/w8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


def _fake_pipeline_live(
    problem_text: str,
    human_feedback: dict | None = None,
    initial_state: dict | None = None,
    data_files: list[str] | None = None,
    llm_config: dict | None = None,
    execution_mode: str = "auto",
    cancel_event: threading.Event | None = None,
):
    state = dict(initial_state or {})
    stage = state.get("current_stage", "init")
    state["problem_text"] = problem_text
    state["execution_mode"] = execution_mode

    if stage == "init":
        yield ("log", "[Analyst] 开始分析题目...", state)
        state = {
            **state,
            "current_stage": "analyst_done",
            "status": "paused" if execution_mode == "step_by_step" else "running",
            "analyst_result": {
                "agent": "Analyst",
                "output": {
                    "background": "生产规划测试背景",
                    "objectives": ["最大化总利润 Z"],
                    "constraints": ["钢材 <= 120", "工时 <= 100"],
                    "key_variables": [{"symbol": "x_A", "meaning": "A产量", "unit": "件"}],
                },
                "tokens_used": 120,
                "elapsed_ms": 15,
            },
            "metrics": {"total_tokens": 120, "total_elapsed_ms": 15},
        }
        yield ("state", "", state)
        if execution_mode == "step_by_step":
            yield ("paused", "analyst_done", state)
            return
        stage = "analyst_done"

    if cancel_event and cancel_event.is_set():
        state = {**state, "status": "cancelled"}
        yield ("cancelled", "在 Modeler 前中止", state)
        return

    if stage == "analyst_done":
        yield ("log", "[Modeler] 检索相似模型...", state)
        state = {
            **state,
            "current_stage": "modeler_done",
            "status": "paused" if execution_mode == "step_by_step" else "running",
            "modeler_result": {
                "agent": "Modeler",
                "output": {
                    "recommended_models": [
                        {
                            "name": "线性规划模型",
                            "suitability": "高",
                            "rationale": "目标与约束均线性",
                        }
                    ],
                    "assumptions": ["市场需求确定"],
                    "solution_framework": "单纯形法求解",
                },
                "tokens_used": 180,
                "elapsed_ms": 20,
            },
            "metrics": {"total_tokens": 300, "total_elapsed_ms": 35},
        }
        yield ("state", "", state)
        if execution_mode == "step_by_step":
            yield ("paused", "modeler_done", state)
            return
        stage = "modeler_done"

    if stage == "modeler_done":
        yield ("log", "[Coder] 执行求解代码...", state)
        state = {
            **state,
            "current_stage": "coder_done",
            "status": "paused" if execution_mode == "step_by_step" else "running",
            "coder_result": {
                "agent": "Coder",
                "output": {
                    "sub_results": [
                        {
                            "sub_q": 1,
                            "objective": "最大化总利润 Z",
                            "code": "print('Z=1350')",
                            "output": "Z=1350",
                            "success": True,
                            "verified": True,
                        }
                    ],
                    "numerical_results": {"q1": {"stdout": "Z=1350"}},
                    "numerical_analysis": "最优解 Z=1350。",
                    "plots": [_TINY_PNG_B64],
                    "image_base64": _TINY_PNG_B64,
                },
                "tokens_used": 250,
                "elapsed_ms": 25,
            },
            "metrics": {"total_tokens": 550, "total_elapsed_ms": 60},
        }
        yield ("state", "", state)
        if execution_mode == "step_by_step":
            yield ("paused", "coder_done", state)
            return
        stage = "coder_done"

    if stage == "coder_done":
        yield ("log", "[Writer] 撰写论文终稿...", state)
        state = {
            **state,
            "current_stage": "writer_done",
            "status": "completed",
            "writer_result": {
                "agent": "Writer",
                "output": {
                    "abstract": "初始摘要内容 Z=1350",
                    "problem_restatement": "重述内容",
                    "assumptions_section": "1. 假设一",
                    "notations_table": "| 符号 | 含义 |\n|---|---|\n| $x_A$ | 产量 |",
                    "model_formulation": "$\max Z = 40x_A + 30x_B$",
                    "result_analysis": "结果分析段落",
                },
                "tokens_used": 300,
                "elapsed_ms": 30,
            },
            "metrics": {"total_tokens": 850, "total_elapsed_ms": 90},
        }
        yield ("state", "", state)


class TestPhase2API(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="mathagent_api_test_"))
        self._orig_tmp = config.TMP_DIR
        config.TMP_DIR = str(self._tmp_dir)
        self.store = SessionStore(self._tmp_dir / "test_sessions.db")
        self.manager = SessionRunManager()
        self.app = create_app(
            store=self.store,
            run_manager=self.manager,
            export_root=self._tmp_dir / "exports",
        )
        self.client = TestClient(self.app)

    def tearDown(self):
        config.TMP_DIR = self._orig_tmp
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def test_sanitize_log_and_never_store_api_key(self):
        cleaned = sanitize_log_line(f"图数据 data:image/png;base64,{'A'*120} 完成")
        self.assertIn("image_base64 omitted", cleaned)
        self.assertNotIn("A" * 40, cleaned)

        s = self.store.create_session(
            problem_text="测试题干",
            llm_meta={
                "default": {
                    "provider": "openai",
                    "base_url": "https://api.example.com/v1",
                    "api_key": "sk-secret-value-12345",
                    "model": "gpt-4o",
                }
            },
        )
        raw_json = json.dumps(s)
        self.assertNotIn("sk-secret-value-12345", raw_json)

    def test_health_presets_and_session_clone(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["ok"])

        p_res = self.client.get("/api/presets")
        self.assertEqual(p_res.status_code, 200)
        presets = p_res.json()["presets"]
        ids = {p["id"] for p in presets}
        self.assertIn("lp_production", ids)
        self.assertIn("csv_supply_chain", ids)

        # Apply CSV preset -> stages CSV files into session inputs and populates data_context
        create_res = self.client.post("/api/presets/csv_supply_chain/session")
        self.assertEqual(create_res.status_code, 200)
        session = create_res.json()["session"]
        sid = session["id"]
        self.assertEqual(len(session["state"]["data_files"]), 2)
        self.assertIn("station_demand.csv", session["state"]["data_context"])

        # Clone session for solution comparison
        clone_res = self.client.post(f"/api/sessions/{sid}/clone", json={"title": "方案B"})
        self.assertEqual(clone_res.status_code, 200)
        cloned = clone_res.json()["session"]
        self.assertNotEqual(cloned["id"], sid)
        self.assertEqual(cloned["title"], "方案B")
        self.assertEqual(len(cloned["state"]["data_files"]), 2)
        self.assertIn(cloned["id"], cloned["state"]["data_files"][0])

        # List & delete
        list_res = self.client.get("/api/sessions")
        self.assertEqual(len(list_res.json()["sessions"]), 2)
        del_res = self.client.delete(f"/api/sessions/{cloned['id']}")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(len(self.client.get("/api/sessions").json()["sessions"]), 1)

    def test_upload_csv_and_pdf(self):
        s_res = self.client.post("/api/sessions", json={"title": "上传测试", "problem_text": "初始题干"})
        sid = s_res.json()["session"]["id"]

        csv_bytes = b"col_a,col_b\n1,10\n2,20\n"
        with patch("api.main.extract_text_from_pdf", return_value="PDF提取的数学建模题目补充条件"):
            up_res = self.client.post(
                f"/api/sessions/{sid}/upload",
                files=[
                    ("files", ("metrics.csv", io.BytesIO(csv_bytes), "text/csv")),
                    ("files", ("problem.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf")),
                ],
                data={"append_pdf_to_problem": "true"},
            )
        self.assertEqual(up_res.status_code, 200)
        body = up_res.json()
        self.assertEqual(sorted(body["uploaded"]), ["metrics.csv", "problem.pdf"])
        self.assertIn("PDF提取的数学建模题目补充条件", body["session"]["problem_text"])
        self.assertIn("metrics.csv", body["data_context"])

    def test_config_test_endpoint(self):
        with (
            patch.dict("os.environ", {"TAVILY_API_KEY": ""}, clear=False),
            patch(
                "api.main.test_llm_connection",
                return_value={
                    "ok": True,
                    "message": "连接成功",
                    "latency_ms": 42,
                    "multimodal": True,
                    "resolved": {"provider": "openai", "model": "gpt-4o"},
                },
            ),
        ):
            res = self.client.post(
                "/api/config/test",
                json={
                    "agent": "writer",
                    "provider": "openai",
                    "base_url": "https://api.openai.com/v1",
                    "api_key": "sk-test",
                    "model": "gpt-4o",
                    "tavily_api_key": "",
                },
            )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["ok"])
        self.assertTrue(data["multimodal"])
        self.assertFalse(data["tavily"]["configured"])

    def test_step_by_step_run_resume_sse_manuscript_and_export(self):
        s_res = self.client.post(
            "/api/sessions",
            json={"title": "步进测试", "problem_text": "求 Z 最大值", "execution_mode": "step_by_step"},
        )
        sid = s_res.json()["session"]["id"]

        with patch("api.runner.run_pipeline_live", side_effect=_fake_pipeline_live):
            run_res = self.client.post(
                f"/api/sessions/{sid}/run",
                json={"execution_mode": "step_by_step", "llm_config": {"default": {"api_key": "sk-abc"}}},
            )
            self.assertEqual(run_res.status_code, 200)
            self.manager.wait_for(sid, timeout=5.0)

            # Check paused after analyst
            after_1 = self.client.get(f"/api/sessions/{sid}").json()["session"]
            self.assertEqual(after_1["status"], "paused")
            self.assertEqual(after_1["current_stage"], "analyst_done")

            # Check SSE stream replays backlog + done
            sse_res = self.client.get(f"/api/sessions/{sid}/events")
            self.assertEqual(sse_res.status_code, 200)
            self.assertIn("event: paused", sse_res.text)
            self.assertIn("event: done", sse_res.text)

            # Edit Analyst output via override_state and resume remaining steps in auto mode
            res_2 = self.client.post(
                f"/api/sessions/{sid}/resume",
                json={
                    "execution_mode": "auto",
                    "override_state": {
                        "analyst_result": {"output": {"objectives": ["最大化利润 Z（用户修订）"]}}
                    },
                },
            )
            self.assertEqual(res_2.status_code, 200)
            self.manager.wait_for(sid, timeout=5.0)

        done_sess = self.client.get(f"/api/sessions/{sid}").json()["session"]
        self.assertEqual(done_sess["status"], "completed")
        self.assertEqual(done_sess["current_stage"], "writer_done")
        self.assertEqual(done_sess["metrics"]["total_tokens"], 850)

        # Edit manuscript abstract
        patch_res = self.client.patch(
            f"/api/sessions/{sid}/manuscript",
            json={"abstract": "人工修订后的最终摘要 Z=1350。"},
        )
        self.assertEqual(patch_res.status_code, 200)
        self.assertIn("人工修订后的最终摘要", patch_res.json()["full_markdown"])

        # Export & download zip
        exp_res = self.client.post(f"/api/sessions/{sid}/export")
        self.assertEqual(exp_res.status_code, 200)
        dl_url = exp_res.json()["download_url"]

        dl_res = self.client.get(dl_url)
        self.assertEqual(dl_res.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(dl_res.content), "r") as zf:
            names = set(zf.namelist())
            self.assertIn("paper.md", names)
            self.assertIn("paper.tex", names)
            self.assertIn("paper.docx", names)
            self.assertIn("figures/fig_1.png", names)
            md_content = zf.read("paper.md").decode("utf-8")
            self.assertIn("人工修订后的最终摘要", md_content)

    def test_cancel_pipeline_endpoint(self):
        s_res = self.client.post(
            "/api/sessions",
            json={"title": "中止测试", "problem_text": "测试中止"},
        )
        sid = s_res.json()["session"]["id"]

        started = threading.Event()

        def _slow_live(problem_text, **kwargs):
            cancel_ev = kwargs.get("cancel_event")
            st = dict(kwargs.get("initial_state") or {})
            started.set()
            for _ in range(40):
                if cancel_ev and cancel_ev.is_set():
                    yield ("cancelled", "测试已中止", {**st, "status": "cancelled"})
                    return
                time.sleep(0.02)

        with patch("api.runner.run_pipeline_live", side_effect=_slow_live):
            self.client.post(f"/api/sessions/{sid}/run", json={"execution_mode": "auto"})
            self.assertTrue(started.wait(timeout=2.0))
            c_res = self.client.post(f"/api/sessions/{sid}/cancel")
            self.assertEqual(c_res.status_code, 200)
            self.assertTrue(c_res.json()["cancelled"])
            self.manager.wait_for(sid, timeout=5.0)

        final = self.client.get(f"/api/sessions/{sid}").json()["session"]
        self.assertEqual(final["status"], "cancelled")

    def test_cancel_detaches_stubborn_blocked_worker_quickly(self):
        # Fast detach threshold so test finishes cleanly under 1s
        fast_mgr = SessionRunManager(cancel_detach_seconds=0.25)
        app = create_app(
            store=self.store,
            run_manager=fast_mgr,
            export_root=self._tmp_dir / "exports",
        )
        client = TestClient(app)

        s_res = client.post(
            "/api/sessions",
            json={"title": "阻塞强退测试", "problem_text": "阻塞测试"},
        )
        sid = s_res.json()["session"]["id"]

        started = threading.Event()
        release = threading.Event()

        def _blocked_forever(problem_text, **kwargs):
            started.set()
            # Intentionally ignore cancel_event and block synchronously until released
            release.wait(timeout=5.0)
            yield ("log", "late message after detach", {})

        try:
            with patch("api.runner.run_pipeline_live", side_effect=_blocked_forever):
                client.post(f"/api/sessions/{sid}/run", json={"execution_mode": "auto"})
                self.assertTrue(started.wait(timeout=2.0))
                t0 = time.monotonic()
                c_res = client.post(f"/api/sessions/{sid}/cancel")
                self.assertEqual(c_res.status_code, 200)
                self.assertTrue(c_res.json()["cancelled"])

                # Poll briefly until force-detach marks status=cancelled
                status = "running"
                for _ in range(30):
                    cur = client.get(f"/api/sessions/{sid}").json()
                    status = cur["session"]["status"]
                    if status == "cancelled" and not cur["active"]:
                        break
                    time.sleep(0.05)

                elapsed = time.monotonic() - t0
                self.assertEqual(status, "cancelled")
                self.assertLess(elapsed, 1.5)
        finally:
            release.set()
            fast_mgr.wait_for(sid, timeout=2.0)

    def test_coder_direct_sandbox_execute_and_constraint_checks(self):
        s_res = self.client.post(
            "/api/sessions",
            json={"title": "沙箱微调", "problem_text": "求最大值"},
        )
        sid = s_res.json()["session"]["id"]

        # Seed existing coder_result in session state
        self.store.update_session(
            sid,
            state={
                **s_res.json()["session"]["state"],
                "current_stage": "coder_done",
                "coder_result": {
                    "agent": "Coder",
                    "output": {
                        "sub_results": [
                            {
                                "sub_q": 1,
                                "objective": "最大化 Z",
                                "code": "print('old')",
                                "output": "old",
                                "success": True,
                                "verified": True,
                            }
                        ],
                        "numerical_results": {"q1": {"stdout": "old"}},
                    },
                },
            },
        )

        # 1. Valid code with passing [校验] lines runs in real MCP sandbox without LLM
        res_ok = self.client.post(
            f"/api/sessions/{sid}/coder/execute",
            json={
                "sub_q": 1,
                "code": (
                    "z = 1350\n"
                    "print('Z =', z)\n"
                    "print('[校验] 钢材约束 120 <= 120: 满足')\n"
                    "print('[校验] 工时约束 96 <= 100: 满足')\n"
                ),
            },
        )
        self.assertEqual(res_ok.status_code, 200)
        sub_ok = res_ok.json()["sub_result"]
        self.assertTrue(sub_ok["verified"])
        self.assertEqual(len(sub_ok["constraint_checks"]), 2)
        self.assertTrue(all(c["passed"] for c in sub_ok["constraint_checks"]))

        # 2. Code reporting a failing [校验] constraint violation triggers needs_review
        res_fail = self.client.post(
            f"/api/sessions/{sid}/coder/execute",
            json={
                "sub_q": 1,
                "code": (
                    "print('Z = 2000')\n"
                    "print('[校验] 钢材约束 150 <= 120: 不满足，超限')\n"
                ),
            },
        )
        self.assertEqual(res_fail.status_code, 200)
        sub_fail = res_fail.json()["sub_result"]
        self.assertFalse(sub_fail["verified"])
        self.assertFalse(sub_fail["constraint_checks"][0]["passed"])
        self.assertTrue(res_fail.json()["session"]["needs_review"])

    def test_zero_config_demos_and_mcm_booktabs_export(self):
        res = self.client.get("/api/demos")
        self.assertEqual(res.status_code, 200)
        demos = res.json()["demos"]
        keys = {d["demo_key"] for d in demos}
        self.assertIn("demo_cumcm_2023a", keys)
        self.assertIn("demo_mcm_coldchain", keys)

        # Create completed MCM demo session without LLM keys and export zip directly
        s_res = self.client.post("/api/demos/demo_mcm_coldchain/session")
        self.assertEqual(s_res.status_code, 200)
        sess = s_res.json()["session"]
        self.assertEqual(sess["status"], "completed")
        self.assertEqual(sess["state"]["contest_mode"], "mcm")

        exp_res = self.client.post(f"/api/sessions/{sess['id']}/export")
        self.assertEqual(exp_res.status_code, 200)
        dl_res = self.client.get(exp_res.json()["download_url"])
        self.assertEqual(dl_res.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(dl_res.content), "r") as zf:
            tex = zf.read("paper.tex").decode("utf-8")
            self.assertIn("\\documentclass[12pt,letterpaper]{article}", tex)
            self.assertIn("\\toprule", tex)
            self.assertIn("\\bottomrule", tex)


if __name__ == "__main__":
    unittest.main()
