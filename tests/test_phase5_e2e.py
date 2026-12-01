"""
Phase 5 launcher & live HTTP E2E smoke test.
Spins up FastAPI via uvicorn on a real localhost ephemeral port and verifies:
  - NO_PROXY / ProxyHandler({}) localhost access
  - Presets -> CSV session creation -> Manuscript edit -> Zip deliverable export & download
  - start.py environment configuration
"""
from __future__ import annotations

import io
import json
import shutil
import socket
import tempfile
import threading
import unittest
import urllib.request
import zipfile
from pathlib import Path

import uvicorn

import config
import start
from api.main import create_app
from api.runner import SessionRunManager
from api.store import SessionStore


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestPhase5E2E(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="mathagent_e2e_"))
        self._orig_tmp = config.TMP_DIR
        config.TMP_DIR = str(self._tmp_dir)
        self.store = SessionStore(self._tmp_dir / "e2e_sessions.db")
        self.app = create_app(
            store=self.store,
            run_manager=SessionRunManager(),
            export_root=self._tmp_dir / "exports",
        )
        self.port = _find_free_port()
        uv_cfg = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=self.port,
            log_level="warning",
        )
        self.server = uvicorn.Server(uv_cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        ready = start.wait_for_http(f"http://127.0.0.1:{self.port}/api/health", timeout=10.0)
        self.assertTrue(ready, "Live uvicorn server failed to become healthy")

    def tearDown(self):
        self.server.should_exit = True
        self.thread.join(timeout=5.0)
        config.TMP_DIR = self._orig_tmp
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _http_json(self, path: str, method: str = "GET", body: dict | None = None) -> dict:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        with opener.open(req, timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_launcher_env_and_live_http_roundtrip(self):
        env = start.configure_runtime_env(api_port=8123)
        self.assertIn("127.0.0.1", env["NO_PROXY"])
        self.assertEqual(env["MATHAGENT_API_ORIGIN"], "http://127.0.0.1:8123")

        health = self._http_json("/api/health")
        self.assertTrue(health["ok"])

        created = self._http_json("/api/presets/csv_supply_chain/session", method="POST", body={})
        sid = created["session"]["id"]
        self.assertIn("station_demand.csv", created["session"]["state"]["data_context"])

        # Simulate writer output and edit manuscript + export real zip over HTTP
        self.store.update_session(
            sid,
            state={
                **created["session"]["state"],
                "writer_result": {
                    "agent": "Writer",
                    "output": {
                        "abstract": "初始摘要",
                        "problem_restatement": "问题重述",
                        "assumptions_section": "假设",
                        "notations_table": "| 符号 | 含义 |\n|---|---|",
                        "model_formulation": "公式",
                        "result_analysis": "分析",
                    },
                },
            },
        )
        self._http_json(
            f"/api/sessions/{sid}/manuscript",
            method="PATCH",
            body={"abstract": "E2E 修订摘要"},
        )
        exp = self._http_json(f"/api/sessions/{sid}/export", method="POST", body={})

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{self.port}{exp['download_url']}", timeout=5.0) as dl:
            zip_bytes = dl.read()

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            self.assertIn("paper.md", zf.namelist())
            self.assertIn("paper.docx", zf.namelist())
            self.assertIn("E2E 修订摘要", zf.read("paper.md").decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
