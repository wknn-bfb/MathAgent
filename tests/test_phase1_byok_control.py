"""
tests/test_phase1_byok_control.py — Phase 1 BYOK 运行时配置、Token 统计、分步门控与取消测试
"""
from __future__ import annotations

import sys
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import utils.llm_factory as llm_factory
import agents.coder as coder_mod


class TestLLMFactoryBYOK(unittest.TestCase):
    def test_three_level_config_resolution_and_masking(self):
        runtime_cfg = {
            "default": {
                "provider": "openai_compatible",
                "base_url": "https://custom.api/v1",
                "api_key":  "sk-default-12345678",
                "model":    "qwen-plus",
            },
            "writer": {
                "provider": "anthropic",
                "api_key":  "sk-ant-987654321",
                "model":    "claude-sonnet-4-20250514",
            },
            "tavily_api_key": "tvly-abc123456",
        }
        a_cfg = llm_factory.resolve_agent_config("analyst", runtime_cfg)
        self.assertEqual(a_cfg["base_url"], "https://custom.api/v1")
        self.assertEqual(a_cfg["api_key"], "sk-default-12345678")
        self.assertEqual(a_cfg["model"], "qwen-plus")
        self.assertFalse(a_cfg["is_multimodal"])

        w_cfg = llm_factory.resolve_agent_config("writer", runtime_cfg)
        self.assertEqual(w_cfg["provider"], "anthropic")
        self.assertEqual(w_cfg["api_key"], "sk-ant-987654321")
        self.assertTrue(w_cfg["is_multimodal"])
        self.assertTrue(llm_factory.is_writer_multimodal(runtime_cfg))
        self.assertEqual(llm_factory.resolve_tavily_key(runtime_cfg), "tvly-abc123456")

        masked = llm_factory.mask_llm_config(runtime_cfg)
        self.assertNotIn("12345678", masked["default"]["api_key"])
        self.assertNotIn("987654321", masked["writer"]["api_key"])
        self.assertNotIn("abc123456", masked["tavily_api_key"])

    def test_usage_tracker_extracts_real_tokens(self):
        tracker = llm_factory.UsageTrackerCallback()
        msg = AIMessage(
            content="ok",
            usage_metadata={"input_tokens": 120, "output_tokens": 45, "total_tokens": 165},
        )
        res = LLMResult(generations=[[ChatGeneration(message=msg)]])
        tracker.on_llm_end(res)
        d = tracker.to_dict()
        self.assertEqual(d["input_tokens"], 120)
        self.assertEqual(d["output_tokens"], 45)
        self.assertEqual(d["total_tokens"], 165)
        self.assertEqual(d["llm_calls"], 1)
        self.assertEqual(d["usage_source"], "api")

    def test_test_llm_connection_missing_key_and_mock_success(self):
        with patch.object(llm_factory.config, "DEEPSEEK_API_KEY", None), \
             patch.object(llm_factory.config, "OPENAI_API_KEY", None):
            bad = llm_factory.test_llm_connection({"model": "gpt-4o", "api_key": ""})
            self.assertFalse(bad["ok"])
            self.assertIn("API Key", bad["error"])

        fake_llm = MagicMock()
        fake_llm.invoke.return_value = AIMessage(content="OK")
        with patch.object(llm_factory, "create_chat_model", return_value=fake_llm):
            ok = llm_factory.test_llm_connection(
                {"base_url": "https://x/v1", "api_key": "sk-test", "model": "gpt-4o"}
            )
            self.assertTrue(ok["ok"])
            self.assertTrue(ok["is_multimodal"])
            self.assertEqual(ok["reply_preview"], "OK")


class TestStepByStepAndCancelPipeline(unittest.TestCase):
    def setUp(self):
        self._saved = {
            k: sys.modules.get(k)
            for k in ("agents.analyst", "agents.modeler", "agents.coder", "agents.writer")
        }

        def _make_mod(name: str, ret: dict):
            mod = types.ModuleType(f"agents.{name}")
            setattr(mod, f"run_{name}", MagicMock(return_value=ret))
            if name == "writer":
                setattr(mod, "build_writer_context", MagicMock(return_value={"abstract_anchors": {}}))
            return mod

        sys.modules["agents.analyst"] = _make_mod(
            "analyst",
            {
                "agent": "Analyst",
                "output": {"objectives": ["q1"]},
                "elapsed_ms": 100,
                "tokens_used": 50,
                "usage": {"input_tokens": 30, "output_tokens": 20, "total_tokens": 50, "llm_calls": 1, "usage_source": "api"},
            },
        )
        sys.modules["agents.modeler"] = _make_mod(
            "modeler",
            {
                "agent": "Modeler",
                "output": {"recommended_models": []},
                "elapsed_ms": 200,
                "tokens_used": 80,
                "usage": {"input_tokens": 50, "output_tokens": 30, "total_tokens": 80, "llm_calls": 1, "usage_source": "api"},
            },
        )
        sys.modules["agents.coder"] = _make_mod(
            "coder",
            {
                "agent": "Coder",
                "output": {"sub_results": []},
                "elapsed_ms": 300,
                "tokens_used": 120,
                "usage": {"input_tokens": 70, "output_tokens": 50, "total_tokens": 120, "llm_calls": 2, "usage_source": "api"},
            },
        )
        sys.modules["agents.writer"] = _make_mod(
            "writer",
            {
                "agent": "Writer",
                "output": {"abstract": "ok"},
                "elapsed_ms": 150,
                "tokens_used": 90,
                "usage": {"input_tokens": 40, "output_tokens": 50, "total_tokens": 90, "llm_calls": 1, "usage_source": "api"},
            },
        )

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def test_step_by_step_pauses_and_accumulates_metrics(self):
        from graph.pipeline import run_pipeline_stream

        # Step 1: only analyst runs and pauses
        states_1 = list(run_pipeline_stream("题目", execution_mode="step_by_step"))
        self.assertEqual(len(states_1), 1)
        st = states_1[0]
        self.assertEqual(st["current_stage"], "analyst_done")
        self.assertEqual(st["status"], "paused")
        self.assertEqual(st["metrics"]["total_tokens"], 50)

        # Step 2: resume in step_by_step -> modeler runs and pauses
        states_2 = list(run_pipeline_stream("题目", initial_state=st, execution_mode="step_by_step"))
        self.assertEqual(len(states_2), 1)
        st = states_2[0]
        self.assertEqual(st["current_stage"], "modeler_done")
        self.assertEqual(st["status"], "paused")
        self.assertEqual(st["metrics"]["total_tokens"], 130)

        # Step 3: resume in auto -> coder & writer finish
        states_3 = list(run_pipeline_stream("题目", initial_state=st, execution_mode="auto"))
        self.assertEqual([s["current_stage"] for s in states_3], ["coder_done", "writer_done"])
        final = states_3[-1]
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["metrics"]["total_tokens"], 340)
        self.assertEqual(final["metrics"]["total_elapsed_ms"], 750)
        self.assertEqual(final["metrics"]["total_llm_calls"], 5)

    def test_cancel_event_stops_pipeline_midway(self):
        from graph.pipeline import run_pipeline_live

        cancel_ev = threading.Event()
        orig_analyst = sys.modules["agents.analyst"].run_analyst

        def _analyst_then_cancel(*args, **kwargs):
            res = orig_analyst(*args, **kwargs)
            cancel_ev.set()
            return res

        sys.modules["agents.analyst"].run_analyst = _analyst_then_cancel

        events = list(run_pipeline_live("题目", execution_mode="auto", cancel_event=cancel_ev))
        last_ev = events[-1]
        self.assertEqual(last_ev[0], "cancelled")
        self.assertEqual(last_ev[2]["status"], "cancelled")
        self.assertEqual(last_ev[2]["current_stage"], "analyst_done")
        self.assertEqual(sys.modules["agents.modeler"].run_modeler.call_count, 0)

    def test_cancel_event_detaches_blocked_worker_quickly(self):
        import time
        from graph.pipeline import run_pipeline_live

        started = threading.Event()
        release = threading.Event()
        cancel_ev = threading.Event()

        def _blocking_analyst(*args, **kwargs):
            started.set()
            release.wait(timeout=5.0)
            return {"agent": "Analyst", "output": {"objectives": ["q1"]}}

        sys.modules["agents.analyst"].run_analyst = _blocking_analyst

        events = []
        t0 = time.monotonic()

        def _trigger_cancel():
            started.wait(timeout=2.0)
            cancel_ev.set()

        t = threading.Thread(target=_trigger_cancel, daemon=True)
        t.start()
        try:
            for ev in run_pipeline_live("题目", execution_mode="auto", cancel_event=cancel_ev):
                events.append(ev)
        finally:
            release.set()

        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 2.5)
        self.assertEqual(events[-1][0], "cancelled")
        self.assertEqual(events[-1][2]["status"], "cancelled")


class TestOfflineEmbeddingCache(unittest.TestCase):
    def test_resolve_embed_model_source_prefers_local_snapshot(self):
        from rag.retriever import resolve_embed_model_source

        src = resolve_embed_model_source("BAAI/bge-small-zh-v1.5")
        self.assertTrue(len(src) > 0)
        # On machines where the model snapshot is cached, it resolves directly to a local directory
        import os
        if os.path.isdir(src):
            self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")


class TestCoderCancellation(unittest.TestCase):
    def test_coder_stops_before_second_subquestion_on_cancel(self):
        cancel_ev = threading.Event()
        analyst_res = {"output": {"background": "b", "constraints": [], "objectives": ["q1", "q2"]}}
        modeler_res = {"output": {"recommended_models": [{"name": "LP"}], "assumptions": [], "solution_framework": "LP"}}

        def _fake_step(*args, **kwargs):
            cancel_ev.set()
            return {
                "success": True,
                "stdout": "res=10",
                "stderr": "",
                "code": "print('res=10')",
                "plot_code": "",
                "plot_path": "",
                "image_base64": "",
                "plot_description": "",
                "numerical_results": {"ans": 10},
                "tool_calls": 1,
                "messages": [],
            }

        with patch.object(coder_mod, "_get_llm", return_value=object()), \
             patch.object(coder_mod, "create_react_agent", return_value=object()), \
             patch.object(coder_mod, "_run_react_step", side_effect=_fake_step):
            res = coder_mod.run_coder(analyst_res, modeler_res, verbose=False, cancel_event=cancel_ev)

        self.assertTrue(res["output"]["cancelled"])
        self.assertEqual(len(res["output"]["sub_results"]), 1)
        coder_mod.cleanup_coder_session(res)


if __name__ == "__main__":
    unittest.main(verbosity=2)
