"""
tests/test_step_c_streaming.py — Step C LangGraph 图级断点续跑、人工指导注入与实时流式验证
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TestLangGraphResumeAndLiveStream(unittest.TestCase):
    def setUp(self):
        self._saved = {
            k: sys.modules.get(k)
            for k in ("agents.analyst", "agents.modeler", "agents.coder", "agents.writer")
        }
        self.calls: list[tuple[str, dict]] = []

        def _make_mod(name: str, ret: dict):
            mod = types.ModuleType(f"agents.{name}")

            def _fn(*args, **kwargs):
                self.calls.append((name, kwargs))
                cb = kwargs.get("on_event")
                if cb:
                    cb(f"[{name.title()}] step progress")
                return ret

            setattr(mod, f"run_{name}", _fn)
            if name == "writer":
                setattr(mod, "build_writer_context", MagicMock(return_value={"abstract_anchors": {}}))
            return mod

        sys.modules["agents.analyst"] = _make_mod("analyst", {"agent": "Analyst", "output": {"objectives": ["q1"]}})
        sys.modules["agents.modeler"] = _make_mod("modeler", {"agent": "Modeler", "output": {"recommended_models": []}})
        sys.modules["agents.coder"]   = _make_mod("coder",   {"agent": "Coder",   "output": {"sub_results": []}})
        sys.modules["agents.writer"]  = _make_mod("writer",  {"agent": "Writer",  "output": {"abstract": "ok"}})

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def test_graph_resume_from_analyst_done_skips_analyst(self):
        from graph.pipeline import run_pipeline_stream

        init_state = {
            "problem_text":   "题目",
            "analyst_result": {"agent": "Analyst", "output": {"objectives": ["q1"]}},
            "modeler_result": {},
            "coder_result":   {},
            "writer_result":  {},
            "human_feedback": {"modeler_note": "优先用粒子群算法"},
            "current_stage":  "analyst_done",
            "error_log":      [],
            "needs_review":   False,
        }
        states = list(run_pipeline_stream("题目", initial_state=init_state))
        self.assertEqual([s["current_stage"] for s in states], ["modeler_done", "coder_done", "writer_done"])
        called_names = [c[0] for c in self.calls]
        self.assertEqual(called_names, ["modeler", "coder", "writer"])
        self.assertEqual(self.calls[0][1].get("feedback_note"), "优先用粒子群算法")

    def test_live_stream_emits_log_and_state_events(self):
        from graph.pipeline import run_pipeline_live

        init_state = {
            "problem_text":   "题目",
            "analyst_result": {"agent": "Analyst", "output": {"objectives": ["q1"]}},
            "modeler_result": {"agent": "Modeler", "output": {"recommended_models": []}},
            "coder_result":   {},
            "writer_result":  {},
            "human_feedback": {"coder_note": "请用 NSGA-II"},
            "current_stage":  "modeler_done",
            "error_log":      [],
            "needs_review":   False,
        }
        events = list(run_pipeline_live("题目", initial_state=init_state))
        logs = [e[1] for e in events if e[0] == "log"]
        states = [e[2] for e in events if e[0] == "state"]

        self.assertTrue(any("[Coder]" in line for line in logs))
        self.assertEqual([s["current_stage"] for s in states], ["coder_done", "writer_done"])
        self.assertEqual(self.calls[0][1].get("feedback_note"), "请用 NSGA-II")


class TestGradioAppBuild(unittest.TestCase):
    def test_build_app_succeeds(self):
        from app.app import build_app
        demo = build_app()
        self.assertIsNotNone(demo)


if __name__ == "__main__":
    unittest.main(verbosity=2)
