"""
tests/test_a2_features.py — Step A2 数据附件、PDF解析、跨小问传递与自检验证（无外部 LLM 调用）
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from langchain_core.messages import AIMessage, ToolMessage

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.data_loader import build_data_context, extract_text_from_pdf
from mcp_server import python_executor, cleanup_session
import agents.coder as coder_mod


class TestDataLoaderAndSandbox(unittest.TestCase):
    SESSION = "unit_test_a2"

    def tearDown(self):
        cleanup_session(self.SESSION)

    def test_extract_pdf_text_from_real_problem(self):
        pdf = ROOT / "data" / "problems" / "2023A.pdf"
        if not pdf.exists():
            self.skipTest("2023A.pdf not found")
        text = extract_text_from_pdf(str(pdf), max_chars=2000)
        self.assertIn("第 1 页", text)
        self.assertGreater(len(text), 100)

    def test_stage_and_inspect_csv_xlsx_and_read_in_sandbox(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "demand.csv"
            xlsx_path = Path(td) / "cost.xlsx"
            pd.DataFrame({"city": ["A", "B"], "demand": [100, 200]}).to_csv(csv_path, index=False)
            pd.DataFrame({"route": ["r1", "r2"], "cost": [12.5, 18.0]}).to_excel(xlsx_path, index=False)

            info = build_data_context([str(csv_path), str(xlsx_path)], session_id=self.SESSION)
            self.assertEqual(set(info["filenames"]), {"demand.csv", "cost.xlsx"})
            self.assertIn("demand.csv", info["summary"])
            self.assertIn("cost.xlsx", info["summary"])
            self.assertIn("Sheet:", info["summary"])

            # 验证沙箱内通过 DATA_DIR / DATA_FILES 读取
            code = """
import os, pandas as pd
assert "demand.csv" in DATA_FILES
df_csv = pd.read_csv(os.path.join(DATA_DIR, "demand.csv"))
df_xls = pd.read_excel(os.path.join(DATA_DIR, "cost.xlsx"))
print("total_demand=", df_csv["demand"].sum())
print("mean_cost=", df_xls["cost"].mean())
"""
            res = python_executor(code, self.SESSION)
            self.assertTrue(res["success"], f"沙箱读取附件失败: {res['stderr']}")
            self.assertIn("total_demand= 300", res["stdout"])
            self.assertIn("mean_cost= 15.25", res["stdout"])


class TestCoderCrossStepAndVerifier(unittest.TestCase):
    def test_cross_step_context_and_verifier_fix_pass(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "input.csv"
            pd.DataFrame({"x": [1, 2, 3]}).to_csv(csv_path, index=False)

            analyst_res = {
                "agent": "Analyst",
                "stage": "problem_analysis",
                "output": {
                    "background": "数据优化问题",
                    "constraints": ["x > 0"],
                    "objectives": ["读取附件并计算均值", "基于均值求目标值"],
                },
            }
            modeler_res = {
                "agent": "Modeler",
                "stage": "model_selection",
                "output": {
                    "recommended_models": [{"name": "均值优化模型", "reason": "适用"}],
                    "assumptions": ["数据有效"],
                    "solution_framework": "两阶段计算",
                },
            }

            prompts_seen: list[str] = []
            step_call = {"n": 0}

            class FakeAgent:
                def invoke(self, inputs, config=None):
                    step_call["n"] += 1
                    n = step_call["n"]
                    prompt = inputs["messages"][0].content
                    prompts_seen.append(prompt)

                    if n == 1:
                        # 第 1 次：故意产出一个没有引用 DATA_DIR 的代码，触发一次自检修正
                        code_str = "print('[校验] val=10')"
                        stdout_str = "[校验] val=10"
                    elif n == 2:
                        # 第 1 小问修正轮：正确读取 DATA_DIR
                        code_str = "import os, pandas as pd\ndf=pd.read_csv(os.path.join(DATA_DIR,'input.csv'))\nprint('[校验] mean=', df['x'].mean())"
                        stdout_str = "[校验] mean= 2.0"
                    else:
                        # 第 2 小问：正常使用 DATA_DIR 并通过校验
                        code_str = "import os\nprint('[校验] opt=', 2.0 * 10) # DATA_DIR"
                        stdout_str = "[校验] opt= 20.0"

                    ai_tc = AIMessage(
                        content="",
                        tool_calls=[{
                            "id": f"tc_{n}",
                            "name": "python_executor",
                            "args": {"code": code_str, "session_id": "s"},
                        }],
                    )
                    tool_msg = ToolMessage(
                        content=json.dumps({"stdout": stdout_str, "stderr": "", "success": True}),
                        name="python_executor",
                        tool_call_id=f"tc_{n}",
                    )
                    ai_final = AIMessage(
                        content=json.dumps({"result_summary": stdout_str, "key_values": {"val": n}})
                    )
                    return {"messages": [ai_tc, tool_msg, ai_final]}

            with patch.object(coder_mod, "_get_llm", return_value=object()), \
                 patch.object(coder_mod, "create_react_agent", return_value=FakeAgent()), \
                 patch.object(coder_mod, "_generate_numerical_analysis", return_value="跨小问结果一致"):
                res = coder_mod.run_coder(
                    analyst_res,
                    modeler_res,
                    verbose=False,
                    data_files=[str(csv_path)],
                )

            # 第 1 小问触发 1 次修正，第 2 小问一次通过，共 3 次 invoke
            self.assertEqual(step_call["n"], 3)
            # 第 2 小问的 prompt 应包含第 1 小问的输出摘要（跨小问传递）
            self.assertIn("mean= 2.0", prompts_seen[2])

            sub_results = res["output"]["sub_results"]
            self.assertTrue(sub_results[0]["verified"])
            self.assertTrue(sub_results[1]["verified"])
            self.assertFalse(res["output"]["needs_review"])
            cleanup_session(res["session_id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
