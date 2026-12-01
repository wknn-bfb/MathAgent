"""
graph/test_pipeline.py
Phase 4 验证脚本

验收标准：
  1. 输入一段赛题文本，四个 Agent 按序执行
  2. 任意一个 Agent 失败时降级继续，不报错
  3. 最终返回完整 GraphState，包含 writer_result

运行方式：
  cd MathAgent/
  python graph/test_pipeline.py
"""

from __future__ import annotations

import json
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

# ────────────────────────────────────────────────────────────────────────────
# Mock Agent 模块（避免依赖真实 LLM / 向量库）
# 按需替换为真实模块以做集成测试
# ────────────────────────────────────────────────────────────────────────────

DEMO_PROBLEM = (
    "2023年全国大学生数学建模竞赛 A 题\n"
    "定日镜场的优化设计\n\n"
    "（1）请建立定日镜场的光学效率模型；\n"
    "（2）在给定约束下，优化定日镜的布局以最大化年均光学效率；\n"
    "（3）分析影响效率的关键参数，给出灵敏度分析。\n"
)

# ── 构造 Mock Agent 返回值 ────────────────────────────────────────────────────

MOCK_ANALYST_RESULT = {
    "sub_questions": [
        "建立定日镜场的光学效率模型",
        "优化定日镜布局",
        "灵敏度分析",
    ],
    "constraints":   ["遮挡约束", "土地面积限制"],
    "rag_sources":   ["2023-A.pdf"],
}

MOCK_MODELER_RESULT = {
    "models": [
        {"name": "余弦效率模型", "formula": "η = cos(θ)·A_eff / A_mirror"},
        {"name": "遮挡损失模型", "formula": "ξ = 1 - f_block"},
    ],
    "references": ["paper_solar_2021.pdf"],
}

MOCK_CODER_RESULT = {
    "sub_results": [
        {"sub_q": 1, "code": "import numpy as np\n# ...", "output": "η_mean = 0.72"},
        {"sub_q": 2, "code": "from scipy.optimize import minimize\n# ...", "output": "最优布局半径 R=100m"},
        {"sub_q": 3, "code": "# 灵敏度分析\n# ...", "output": "关键参数：镜面倾角"},
    ],
    "plots": [],
}

MOCK_WRITER_RESULT = {
    "title":    "定日镜场优化设计的数学模型与求解",
    "abstract": "本文建立了...",
    "sections": ["问题分析", "模型建立", "模型求解", "结果讨论"],
}


def _make_agent_module(name: str, return_value: dict) -> types.ModuleType:
    """创建一个包含 run_{name} 函数的假模块"""
    mod = types.ModuleType(f"agents.{name}")
    mock_fn = MagicMock(return_value=return_value)
    setattr(mod, f"run_{name}", mock_fn)
    if name == "writer":
        setattr(mod, "build_writer_context", MagicMock(return_value={}))
    return mod


_SAVED_AGENT_MODULES: dict[str, types.ModuleType | None] = {}


def _install_mock_agents() -> None:
    for name, val in [
        ("analyst", MOCK_ANALYST_RESULT),
        ("modeler", MOCK_MODELER_RESULT),
        ("coder",   MOCK_CODER_RESULT),
        ("writer",  MOCK_WRITER_RESULT),
    ]:
        key = f"agents.{name}"
        if key not in _SAVED_AGENT_MODULES:
            _SAVED_AGENT_MODULES[key] = sys.modules.get(key)
        sys.modules[key] = _make_agent_module(name, val)


def _uninstall_mock_agents() -> None:
    for key in ["agents.analyst", "agents.modeler", "agents.coder", "agents.writer"]:
        orig = _SAVED_AGENT_MODULES.pop(key, None)
        if orig is None:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = orig


# ────────────────────────────────────────────────────────────────────────────
# 测试套件
# ────────────────────────────────────────────────────────────────────────────

class TestPipelineHappyPath(unittest.TestCase):
    """正常路径：四个 Agent 全部成功"""

    def setUp(self):
        _install_mock_agents()
        from graph.pipeline import run_pipeline  # noqa: import after mock
        self.run_pipeline = run_pipeline

    def tearDown(self):
        _uninstall_mock_agents()

    def test_all_stages_executed(self):
        state = self.run_pipeline(DEMO_PROBLEM)
        self.assertEqual(state["current_stage"], "writer_done")

    def test_needs_review_false(self):
        state = self.run_pipeline(DEMO_PROBLEM)
        self.assertFalse(state["needs_review"])

    def test_error_log_empty(self):
        state = self.run_pipeline(DEMO_PROBLEM)
        self.assertEqual(state["error_log"], [])

    def test_analyst_result_populated(self):
        state = self.run_pipeline(DEMO_PROBLEM)
        self.assertIn("sub_questions", state["analyst_result"])

    def test_modeler_result_populated(self):
        state = self.run_pipeline(DEMO_PROBLEM)
        self.assertIn("models", state["modeler_result"])

    def test_coder_result_populated(self):
        state = self.run_pipeline(DEMO_PROBLEM)
        self.assertIn("sub_results", state["coder_result"])

    def test_writer_result_populated(self):
        state = self.run_pipeline(DEMO_PROBLEM)
        self.assertIn("title", state["writer_result"])

    def test_problem_text_preserved(self):
        state = self.run_pipeline(DEMO_PROBLEM)
        self.assertEqual(state["problem_text"], DEMO_PROBLEM)


class TestPipelineDegradation(unittest.TestCase):
    """降级路径：各 Agent 依次出错，验证流程不中断"""

    def setUp(self):
        _install_mock_agents()

    def tearDown(self):
        _uninstall_mock_agents()

    def _run_with_failing_agent(self, failing_agent: str):
        """令指定 Agent 抛出异常，其余正常，返回最终 State"""
        fail_mod = types.ModuleType(f"agents.{failing_agent}")
        def _boom(*args, **kwargs):
            raise RuntimeError(f"Mock failure in {failing_agent}")
        setattr(fail_mod, f"run_{failing_agent}", _boom)
        if failing_agent == "writer":
            setattr(fail_mod, "build_writer_context", MagicMock(return_value={}))
        sys.modules[f"agents.{failing_agent}"] = fail_mod

        # 重新导入 pipeline（清除缓存确保 mock 生效）
        sys.modules.pop("graph.pipeline", None)
        from graph.pipeline import run_pipeline
        return run_pipeline(DEMO_PROBLEM)

    def test_analyst_fails_pipeline_continues(self):
        state = self._run_with_failing_agent("analyst")
        self.assertEqual(state["current_stage"], "writer_done",
                         "analyst 失败后流程应继续到 writer_done")
        self.assertTrue(state["needs_review"])
        self.assertEqual(len([e for e in state["error_log"] if e["stage"] == "analyst"]), 1)
        # 其他结果仍然存在（mock 正常）
        self.assertIn("models",       state["modeler_result"])
        self.assertIn("sub_results",  state["coder_result"])
        self.assertIn("title",        state["writer_result"])

    def test_modeler_fails_pipeline_continues(self):
        state = self._run_with_failing_agent("modeler")
        self.assertEqual(state["current_stage"], "writer_done")
        self.assertTrue(state["needs_review"])
        self.assertEqual(len([e for e in state["error_log"] if e["stage"] == "modeler"]), 1)
        self.assertIn("sub_questions", state["analyst_result"])
        self.assertIn("title",         state["writer_result"])

    def test_coder_fails_pipeline_continues(self):
        state = self._run_with_failing_agent("coder")
        self.assertEqual(state["current_stage"], "writer_done")
        self.assertTrue(state["needs_review"])
        self.assertEqual(len([e for e in state["error_log"] if e["stage"] == "coder"]), 1)
        self.assertIn("title", state["writer_result"])

    def test_writer_fails_pipeline_completes(self):
        state = self._run_with_failing_agent("writer")
        self.assertEqual(state["current_stage"], "writer_done")
        self.assertTrue(state["needs_review"])
        self.assertEqual(len([e for e in state["error_log"] if e["stage"] == "writer"]), 1)
        # writer 失败：writer_result 应为空 dict
        self.assertEqual(state["writer_result"], {})

    def test_all_agents_fail_returns_complete_state(self):
        """极端情况：全部 Agent 失败，仍返回完整 GraphState"""
        for agent in ["analyst", "modeler", "coder", "writer"]:
            fail_mod = types.ModuleType(f"agents.{agent}")
            def _boom(*a, **kw):
                raise RuntimeError("all fail")
            setattr(fail_mod, f"run_{agent}", _boom)
            if agent == "writer":
                setattr(fail_mod, "build_writer_context", MagicMock(return_value={}))
            sys.modules[f"agents.{agent}"] = fail_mod

        sys.modules.pop("graph.pipeline", None)
        from graph.pipeline import run_pipeline
        state = run_pipeline(DEMO_PROBLEM)

        self.assertEqual(state["current_stage"], "writer_done")
        self.assertTrue(state["needs_review"])
        self.assertEqual(len(state["error_log"]), 4)
        for key in ["analyst_result", "modeler_result", "coder_result", "writer_result"]:
            self.assertIsInstance(state[key], dict)


class TestGraphStateCompleteness(unittest.TestCase):
    """GraphState 结构完整性：确认所有文档规定字段都存在"""

    REQUIRED_KEYS = {
        "problem_text", "analyst_result", "modeler_result",
        "coder_result", "writer_result", "human_feedback",
        "current_stage", "error_log", "needs_review",
    }

    def setUp(self):
        _install_mock_agents()

    def tearDown(self):
        _uninstall_mock_agents()

    def test_all_required_keys_present(self):
        sys.modules.pop("graph.pipeline", None)
        from graph.pipeline import run_pipeline
        state = run_pipeline(DEMO_PROBLEM)
        missing = self.REQUIRED_KEYS - set(state.keys())
        self.assertSetEqual(missing, set(), f"GraphState 缺少字段: {missing}")

    def test_human_feedback_reserved_field(self):
        sys.modules.pop("graph.pipeline", None)
        from graph.pipeline import run_pipeline
        state = run_pipeline(DEMO_PROBLEM)
        self.assertIsInstance(state["human_feedback"], dict,
                              "human_feedback 应为 dict（Phase 5 预留）")


# ────────────────────────────────────────────────────────────────────────────
# 独立运行：打印结构摘要
# ────────────────────────────────────────────────────────────────────────────

def _print_summary(state: dict) -> None:
    """美观打印 GraphState 摘要"""
    print("\n" + "=" * 55)
    print("  MathAgent Phase 4 — Pipeline 运行摘要")
    print("=" * 55)
    print(f"  current_stage : {state['current_stage']}")
    print(f"  needs_review  : {state['needs_review']}")
    print(f"  error_log     : {json.dumps(state['error_log'], ensure_ascii=False, indent=4)}")
    print()
    for key in ["analyst_result", "modeler_result", "coder_result", "writer_result"]:
        val = state[key]
        print(f"  {key:20s}: {list(val.keys()) if val else '(empty)'}")
    print("=" * 55)


if __name__ == "__main__":
    print("━" * 55)
    print("  [1/2] 正在运行 Mock 集成冒烟测试...")
    print("━" * 55)
    _install_mock_agents()
    sys.modules.pop("graph.pipeline", None)
    from graph.pipeline import run_pipeline
    state = run_pipeline(DEMO_PROBLEM)
    _print_summary(state)
    _uninstall_mock_agents()

    print("\n━" * 28)
    print("  [2/2] 正在运行单元测试套件...")
    print("━" * 55)
    loader  = unittest.TestLoader()
    suite   = unittest.TestSuite()
    for cls in [TestPipelineHappyPath, TestPipelineDegradation, TestGraphStateCompleteness]:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
