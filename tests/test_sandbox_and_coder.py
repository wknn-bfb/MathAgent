"""
tests/test_sandbox_and_coder.py — Step A1 沙箱隔离与 Coder 契约单元测试（无外部 LLM 调用）
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, ToolMessage
from mcp_server import python_executor, plot_generator, cleanup_session
import agents.coder as coder_mod


class TestMcpSandbox(unittest.TestCase):
    SESSION = "unit_test_a1"

    def tearDown(self):
        cleanup_session(self.SESSION)
        cleanup_session(f"{self.SESSION}_evil")

    def test_warning_does_not_fail_python_executor(self):
        code = (
            "import warnings\n"
            "warnings.warn('non-fatal warning', UserWarning)\n"
            "print('OK_VAL=123')\n"
        )
        res = python_executor(code, self.SESSION)
        self.assertTrue(res["success"], f"Warning 不应导致失败: {res}")
        self.assertIn("OK_VAL=123", res["stdout"])

    def test_prefix_collision_blocked(self):
        evil_dir = Path(python_executor("print(1)", f"{self.SESSION}_evil")["tmp_dir"])
        target_evil = evil_dir / "escape.txt"
        code = f"""
with open(r"{target_evil}", "w") as f:
    f.write("escaped")
"""
        res = python_executor(code, self.SESSION)
        self.assertFalse(res["success"])
        self.assertIn("PermissionError", res["stderr"])
        self.assertFalse(target_evil.exists())

    def test_network_blocked(self):
        code = (
            "import socket\n"
            "s = socket.socket()\n"
            "s.connect(('127.0.0.1', 80))\n"
        )
        res = python_executor(code, self.SESSION)
        self.assertFalse(res["success"])
        self.assertIn("PermissionError", res["stderr"])

    def test_plot_generator_sandbox_blocks_external_write(self):
        outside = ROOT / "tmp" / "should_not_exist_plot.txt"
        code = f"""
import matplotlib.pyplot as plt
with open(r"{outside}", "w") as f:
    f.write("hack")
plt.plot([1, 2], [3, 4])
"""
        res = plot_generator(code, self.SESSION)
        self.assertFalse(res["success"])
        self.assertIn("PermissionError", res["stderr"])
        self.assertFalse(outside.exists())

    def test_plot_generator_saves_to_tmp_dir(self):
        code = """
import matplotlib.pyplot as plt
plt.figure(figsize=(4, 3))
plt.plot([1, 2, 3], [2, 4, 6])
plt.title("中文标题测试")
"""
        with patch("mcp_server._generate_plot_description", return_value="测试折线图"):
            res = plot_generator(code, self.SESSION)
        self.assertTrue(res["success"], f"绘图失败: {res}")
        self.assertTrue(res["plot_path"])
        self.assertTrue(Path(res["plot_path"]).exists())
        self.assertEqual(res["plot_description"], "测试折线图")


class TestCoderContractAndPartialRerun(unittest.TestCase):
    def test_sub_results_populated_and_partial_rerun(self):
        analyst_res = {
            "agent": "Analyst",
            "stage": "problem_analysis",
            "output": {
                "background": "测试背景",
                "constraints": ["x >= 0"],
                "objectives": ["求小问1最优解", "求小问2敏感性"],
            },
        }
        modeler_res = {
            "agent": "Modeler",
            "stage": "model_selection",
            "output": {
                "recommended_models": [{"name": "线性规划", "reason": "适用"}],
                "assumptions": ["连续"],
                "solution_framework": "LP",
            },
        }

        call_counter = {"n": 0}

        class FakeAgent:
            def invoke(self, inputs, config=None):
                call_counter["n"] += 1
                idx = call_counter["n"]
                code_str = f"print('ans_{idx}=42')"
                ai_tc = AIMessage(
                    content="",
                    tool_calls=[{
                        "id": f"tc_{idx}",
                        "name": "python_executor",
                        "args": {"code": code_str, "session_id": "s"},
                    }],
                )
                tool_msg = ToolMessage(
                    content=f'{{"stdout": "ans_{idx}=42", "stderr": "", "success": true}}',
                    name="python_executor",
                    tool_call_id=f"tc_{idx}",
                )
                ai_final = AIMessage(
                    content='{"result_summary": "完成", "key_values": {"ans": 42}}'
                )
                return {"messages": [ai_tc, tool_msg, ai_final]}

        with patch.object(coder_mod, "_get_llm", return_value=object()), \
             patch.object(coder_mod, "create_react_agent", return_value=FakeAgent()), \
             patch.object(coder_mod, "_generate_numerical_analysis", return_value="数值关联正常"):
            full_res = coder_mod.run_coder(analyst_res, modeler_res, verbose=False)

        self.assertEqual(call_counter["n"], 2)
        sub_results = full_res["output"]["sub_results"]
        self.assertEqual(len(sub_results), 2)
        self.assertEqual(sub_results[0]["sub_q"], 1)
        self.assertIn("ans_1=42", sub_results[0]["code"])
        self.assertEqual(sub_results[1]["output"], "ans_2=42")

        # 局部重算只重跑第 2 小问
        with patch.object(coder_mod, "_get_llm", return_value=object()), \
             patch.object(coder_mod, "create_react_agent", return_value=FakeAgent()), \
             patch.object(coder_mod, "_generate_numerical_analysis", return_value="数值关联正常"):
            rerun_res = coder_mod.run_coder(
                analyst_res,
                modeler_res,
                verbose=False,
                target_sub_questions=[2],
                existing_coder_result=full_res,
            )

        self.assertEqual(call_counter["n"], 3)
        self.assertEqual(rerun_res["output"]["sub_results"][0]["output"], "ans_1=42")
        self.assertEqual(rerun_res["output"]["sub_results"][1]["output"], "ans_3=42")
        cleanup_session(full_res["session_id"])

    def test_nested_list_stream_payload_and_nan_label_not_false_positive(self):
        from langchain_core.messages import HumanMessage

        analyst_res = {
            "agent": "Analyst",
            "stage": "problem_analysis",
            "output": {"background": "测试", "constraints": [], "objectives": ["求解"]},
        }
        modeler_res = {
            "agent": "Modeler",
            "stage": "model_selection",
            "output": {"recommended_models": [{"name": "LP", "reason": "线性"}], "assumptions": [], "solution_framework": "LP"},
        }

        class ValuesStreamAgent:
            def stream(self, inputs, config=None, stream_mode="updates"):
                # 模拟嵌套 LangGraph 下返回的 values 风格 chunk: {'messages': [...]}
                h = HumanMessage(content="go", id="m1")
                ai_tc = AIMessage(
                    content="",
                    id="m2",
                    tool_calls=[{"id": "tc_1", "name": "python_executor", "args": {"code": "print('Z=2200')", "session_id": "s"}}],
                )
                t_msg = ToolMessage(
                    content='{"stdout": "[校验] 无 NaN/inf: True\\nZ=2200", "stderr": "", "success": true}',
                    name="python_executor",
                    tool_call_id="tc_1",
                    id="m3",
                )
                ai_end = AIMessage(content='{"result_summary": "Z=2200", "key_values": {"Z": 2200}}', id="m4")
                yield {"messages": [h]}
                yield {"messages": [h, ai_tc]}
                yield {"messages": [h, ai_tc, t_msg]}
                yield {"messages": [h, ai_tc, t_msg, ai_end]}

        events = []
        with patch.object(coder_mod, "_get_llm", return_value=object()), \
             patch.object(coder_mod, "create_react_agent", return_value=ValuesStreamAgent()), \
             patch.object(coder_mod, "_generate_numerical_analysis", return_value="正常"):
            res = coder_mod.run_coder(
                analyst_res, modeler_res, verbose=False, on_event=events.append
            )

        self.assertFalse(res["output"]["needs_review"])
        self.assertTrue(res["output"]["sub_results"][0]["verified"])
        self.assertTrue(any("调用工具: python_executor" in e for e in events))
        cleanup_session(res["session_id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
