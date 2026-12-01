"""
test_app.py  —  Phase 5 工具函数单元测试
不依赖真实 Agent / Gradio server，仅测试 app.py 中的纯函数。

运行：
    cd MathAgent/
    python test_app.py
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Mock graph.pipeline，避免依赖真实环境（测试导入后立即恢复 sys.modules）────
def _import_app_with_mocks():
    saved_modules = {
        k: sys.modules.get(k)
        for k in ("graph", "graph.pipeline", "gradio")
    }
    try:
        mod = types.ModuleType("graph.pipeline")
        mod.run_pipeline = lambda *a, **kw: {}
        mod.run_pipeline_stream = lambda *a, **kw: iter(())
        mod.run_pipeline_live = lambda *a, **kw: iter(())
        mod.GraphState = dict
        graph_pkg = types.ModuleType("graph")
        graph_pkg.__path__ = [str(ROOT / "graph")]
        sys.modules["graph"] = graph_pkg
        sys.modules["graph.pipeline"] = mod

        gr_mock = types.ModuleType("gradio")
        class _MockComponent:
            def __init__(self, *a, **kw): pass
        for name in ["Blocks","Textbox","Button","Dataframe","Markdown","JSON",
                     "HTML","File","Tab","Tabs","Row","Column","Accordion","State"]:
            setattr(gr_mock, name, _MockComponent)
        gr_mock.update = lambda **kw: kw
        sys.modules["gradio"] = gr_mock

        sys.modules.pop("app.app", None)
        import app.app as app_module
        return app_module
    finally:
        sys.modules.pop("app.app", None)
        for k, orig in saved_modules.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig

_app_mod = _import_app_with_mocks()
_progress_html = _app_mod._progress_html
_safe_get = _app_mod._safe_get
_list_to_df = _app_mod._list_to_df
_models_to_df = _app_mod._models_to_df
_build_code_markdown = _app_mod._build_code_markdown
_status_text = _app_mod._status_text
_build_log = _app_mod._build_log
_export_markdown = _app_mod._export_markdown


# ─────────────────────────────────────────────────────────────────────────────
class TestProgressHtml(unittest.TestCase):

    def test_init_stage_no_active(self):
        html = _progress_html("init", False)
        self.assertIn("progress-bar", html)
        # 没有 active 节点（init 尚未到任何 done）
        self.assertNotIn("active", html.split(".step.active")[0] if ".step.active" in html else "")

    def test_analyst_done_shows_active_and_next_shows_done(self):
        html = _progress_html("analyst_done", False)
        self.assertIn("step active", html)
        html2 = _progress_html("modeler_done", False)
        self.assertIn("step done", html2)

    def test_needs_review_shows_warning(self):
        html = _progress_html("writer_done", True)
        self.assertIn("warn", html)
        self.assertIn("降级", html)

    def test_no_review_no_warning(self):
        html = _progress_html("writer_done", False)
        self.assertNotIn("降级", html)

    def test_unknown_stage_no_crash(self):
        html = _progress_html("nonexistent_stage", False)
        self.assertIn("progress-bar", html)


class TestSafeGet(unittest.TestCase):

    def test_normal_nested(self):
        d = {"a": {"b": {"c": 42}}}
        self.assertEqual(_safe_get(d, "a", "b", "c"), 42)

    def test_missing_key_returns_default(self):
        d = {"a": {}}
        self.assertIsNone(_safe_get(d, "a", "b", "c"))

    def test_explicit_default(self):
        self.assertEqual(_safe_get({}, "x", default="fallback"), "fallback")

    def test_none_value_returns_default(self):
        d = {"a": None}
        self.assertIsNone(_safe_get(d, "a", "b"))

    def test_non_dict_intermediate(self):
        d = {"a": "string"}
        self.assertIsNone(_safe_get(d, "a", "b"))

    def test_empty_path(self):
        d = {"x": 1}
        self.assertEqual(_safe_get(d, "x"), 1)


class TestListToDf(unittest.TestCase):

    def test_normal_list(self):
        df = _list_to_df(["目标A", "目标B"], col="目标")
        self.assertEqual(len(df), 2)

    def test_empty_list(self):
        df = _list_to_df([])
        self.assertEqual(len(df), 0)

    def test_none_treated_as_empty(self):
        df = _list_to_df(None)
        self.assertEqual(len(df), 0)

    def test_default_col_name(self):
        df = _list_to_df(["x"])
        self.assertIn("内容", df.columns)


class TestModelsToDf(unittest.TestCase):

    SAMPLE = [
        {
            "name": "余弦效率模型",
            "applicable_to": "小问1",
            "reason": "适合太阳能场景",
            "limitation": "忽略大气散射",
            "reference_source": "paper_2021.pdf",
        }
    ]

    def test_normal_models(self):
        df = _models_to_df(self.SAMPLE)
        self.assertEqual(len(df), 1)

    def test_chinese_column_names(self):
        df = _models_to_df(self.SAMPLE)
        self.assertIn("模型名称", df.columns)
        self.assertIn("推荐理由", df.columns)

    def test_empty_list(self):
        df = _models_to_df([])
        self.assertEqual(len(df), 0)

    def test_missing_columns_filled(self):
        # 只有 name，其余列缺失，不应报错
        df = _models_to_df([{"name": "模型X"}])
        self.assertIn("模型名称", df.columns)

    def test_extra_columns_ignored(self):
        data = [dict(self.SAMPLE[0], extra_field="ignored")]
        df = _models_to_df(data)
        self.assertNotIn("extra_field", df.columns)


class TestBuildCodeMarkdown(unittest.TestCase):

    def test_empty_returns_placeholder(self):
        md = _build_code_markdown([])
        self.assertIn("无代码", md)

    def test_single_sub_q(self):
        md = _build_code_markdown([{"sub_q": 1, "code": "x=1", "output": "1"}])
        self.assertIn("Question 1", md)
        self.assertIn("```python\nx=1\n```", md)
        self.assertIn("1", md)
        self.assertNotIn("<div", md)

    def test_multiple_sub_q(self):
        items = [
            {"sub_q": 1, "code": "a=1", "output": "ok"},
            {"sub_q": 2, "code": "b=2", "output": "ok"},
        ]
        md = _build_code_markdown(items)
        self.assertIn("Question 1", md)
        self.assertIn("Question 2", md)

    def test_missing_fields_no_crash(self):
        md = _build_code_markdown([{}])
        self.assertIsInstance(md, str)


class TestStatusText(unittest.TestCase):

    def test_success_message(self):
        state = {"current_stage": "writer_done", "needs_review": False}
        txt = _status_text(state)
        self.assertIn("Pipeline 正常", txt)

    def test_review_message(self):
        state = {"current_stage": "coder_done", "needs_review": True}
        txt = _status_text(state)
        self.assertIn("异常降级", txt)

    def test_unknown_stage(self):
        state = {"current_stage": "???", "needs_review": False}
        txt = _status_text(state)
        self.assertIsInstance(txt, str)


class TestBuildLog(unittest.TestCase):

    def test_no_errors(self):
        state = {
            "current_stage": "writer_done",
            "needs_review": False,
            "error_log": [],
            "analyst_result": {},
        }
        log = _build_log(state)
        self.assertIn("No logs or warnings", log)

    def test_with_errors(self):
        state = {
            "current_stage": "writer_done",
            "needs_review": True,
            "error_log": [{"stage": "coder", "error": "RuntimeError: test"}],
            "analyst_result": {},
        }
        log = _build_log(state)
        self.assertIn("coder", log)
        self.assertIn("RuntimeError", log)

    def test_contains_json_dump(self):
        state = {
            "current_stage": "analyst_done",
            "needs_review": False,
            "error_log": [],
        }
        log = _build_log(state)
        self.assertIn("analyst_done", log)

    def test_sanitizes_base64_in_logs(self):
        huge_b64 = "iVBORw0KGgo" + ("A" * 5000)
        state = {
            "current_stage": "coder_done",
            "needs_review": False,
            "error_log": [],
            "coder_result": {
                "output": {
                    "image_base64": huge_b64,
                    "plots": [huge_b64, huge_b64],
                    "numerical_analysis": "ok",
                }
            },
        }
        log = _build_log(state)
        self.assertNotIn("A" * 100, log)
        self.assertIn("base64 omitted", log)
        self.assertIn("ok", log)


class TestExportMarkdown(unittest.TestCase):

    def test_empty_state_no_crash(self):
        md = _export_markdown({})
        self.assertIn("空", md)

    def test_full_output(self):
        state = {
            "writer_result": {
                "output": {
                    "abstract":            "本文建立了…",
                    "assumptions_section": "假设1：…",
                    "result_analysis":     "结论：最优布局为…",
                }
            }
        }
        md = _export_markdown(state)
        self.assertIn("摘要", md)
        self.assertIn("本文建立了", md)
        self.assertIn("假设1", md)
        self.assertIn("结论", md)

    def test_partial_output_no_crash(self):
        state = {"writer_result": {"output": {"abstract": "仅摘要"}}}
        md = _export_markdown(state)
        self.assertIn("仅摘要", md)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()
    for cls in [
        TestProgressHtml, TestSafeGet, TestListToDf,
        TestModelsToDf, TestBuildCodeMarkdown,
        TestStatusText, TestBuildLog, TestExportMarkdown,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
