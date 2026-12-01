"""
tests/test_step_d_writer_export.py — Step D Writer 多图多模态、完整论文章节与打包导出单元测试
"""
from __future__ import annotations

import base64
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import agents.writer as writer_mod
from utils.exporter import (
    build_latex_document,
    build_markdown_document,
    export_deliverable_bundle,
)


def _dummy_png_b64() -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), color=(26, 115, 232)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class TestMultimodalConfigAndMultiPlot(unittest.TestCase):
    def test_writer_is_multimodal_supports_claude_and_gpt4o(self):
        orig = config.WRITER_MODEL
        try:
            config.WRITER_MODEL = "claude-sonnet-4-20250514"
            self.assertTrue(config.writer_is_multimodal())
            config.WRITER_MODEL = "gpt-4o"
            self.assertTrue(config.writer_is_multimodal())
            config.WRITER_MODEL = "deepseek-chat"
            self.assertFalse(config.writer_is_multimodal())
        finally:
            config.WRITER_MODEL = orig

    def test_build_writer_context_collects_multiple_plots_and_full_numbers(self):
        b1, b2 = _dummy_png_b64(), _dummy_png_b64()
        analyst_res = {
            "output": {
                "background": "能源调度",
                "objectives": ["优化布局", "灵敏度分析"],
                "constraints": ["面积 <= 1000"],
                "key_variables": ["镜面倾角", "年均效率"],
            }
        }
        modeler_res = {
            "output": {
                "recommended_models": [{"name": "整数规划", "applicable_to": "优化布局", "reason": "适用"}],
                "assumptions": ["忽略风载扰动"],
                "solution_framework": "两阶段优化",
            }
        }
        coder_res = {
            "output": {
                "sub_results": [
                    {
                        "sub_q": 1,
                        "output": ("x" * 350) + "\n年均光学效率: 0.782",
                        "plot_description": "图1说明",
                        "numerical_results": {"key_values": {"效率": 0.782}},
                    },
                    {
                        "sub_q": 2,
                        "output": "灵敏度系数: 0.145",
                        "plot_description": "图2说明",
                        "numerical_results": {"key_values": {"灵敏度": 0.145}},
                    },
                ],
                "numerical_results": {"q1": {"objective": "优化布局", "stdout": "x" * 300, "result": {}}},
                "numerical_analysis": "效率达 0.782",
                "plots": [b1, b2],
                "image_base64": b1,
                "needs_review": False,
            }
        }

        ctx = writer_mod.build_writer_context(analyst_res, modeler_res, coder_res)
        self.assertEqual(len(ctx["plots"]), 2)
        self.assertEqual(len(ctx["plot_descriptions"]), 2)
        anchors = ctx["abstract_anchors"]["key_numbers"]
        self.assertEqual(anchors.get("效率"), 0.782)
        self.assertEqual(anchors.get("灵敏度"), 0.145)

    def test_run_writer_generates_all_sections_multimodal(self):
        b1, b2 = _dummy_png_b64(), _dummy_png_b64()
        ctx = {
            "background": "能源调度",
            "objectives": ["优化布局"],
            "constraints": ["面积 <= 1000"],
            "key_variables": ["镜面倾角"],
            "models": [{"name": "整数规划", "applicable_to": "优化布局", "reason": "适用"}],
            "assumptions": ["假设1"],
            "solution_framework": "两阶段优化",
            "num_results": {"q1": {"objective": "优化布局", "stdout": "效率: 0.78", "result": {"效率": 0.78}}},
            "numerical_analysis": "效率达 0.78",
            "plot_description": "图1",
            "plot_descriptions": ["图1", "图2"],
            "plots": [b1, b2],
            "image_base64": b1,
            "abstract_anchors": {"model_names": ["整数规划"], "key_numbers": {"效率": 0.78}, "constraints_met": True},
        }

        class FakeResp:
            def __init__(self, text):
                self.content = text

        class FakeLLM:
            def __init__(self):
                self.image_counts = []

            def __call__(self, prompt_val, *args, **kwargs):
                msgs = prompt_val.to_messages() if hasattr(prompt_val, "to_messages") else prompt_val
                return self.invoke(msgs, **kwargs)

            def invoke(self, messages, **kwargs):
                for m in messages:
                    if isinstance(getattr(m, "content", None), list):
                        self.image_counts.append(
                            sum(1 for block in m.content if block.get("type") == "image_url")
                        )
                return FakeResp("基于整数规划模型，求解效率为 0.78，满足约束。")

        fake_llm = FakeLLM()
        orig = config.WRITER_MODEL
        try:
            config.WRITER_MODEL = "claude-sonnet-4-20250514"
            with patch.object(writer_mod, "_get_writer_llm", return_value=fake_llm):
                res = writer_mod.run_writer(ctx, verbose=False)
        finally:
            config.WRITER_MODEL = orig

        out = res["output"]
        self.assertEqual(out["mode"], "multimodal")
        for key in (
            "abstract",
            "problem_restatement",
            "assumptions_section",
            "notations_table",
            "model_formulation",
            "result_analysis",
        ):
            self.assertTrue(out.get(key), f"缺少论文章节: {key}")
        # 摘要与结果分析均收到了 2 张图
        self.assertEqual(fake_llm.image_counts, [2, 2])


class TestAcademicExporter(unittest.TestCase):
    def test_export_deliverable_bundle_zip(self):
        b1, b2 = _dummy_png_b64(), _dummy_png_b64()
        state = {
            "problem_text": "2023A 定日镜场优化设计\n详细问题描述...",
            "coder_result": {
                "output": {
                    "plots": [b1, b2],
                    "image_base64": b1,
                }
            },
            "writer_result": {
                "output": {
                    "abstract": "本文采用整数规划求得效率 0.782。",
                    "problem_restatement": "需要对定日镜场进行光学效率建模与布局优化。",
                    "assumptions_section": "1. 假设太阳光为平行光。",
                    "notations_table": "| 符号 | 含义 | 单位 |\n| --- | --- | --- |\n| $x_i$ | 镜面位置 | m |",
                    "model_formulation": "目标函数 $\\max \\eta$。",
                    "result_analysis": "最大效率达到 0.782。",
                }
            },
        }

        md = build_markdown_document(state, ["figures/fig_1.png"])
        self.assertIn("问题重述与分析", md)
        self.assertIn("模型建立与求解", md)
        self.assertIn("figures/fig_1.png", md)

        tex = build_latex_document(state, ["figures/fig_1.png"])
        self.assertIn("\\documentclass[12pt,a4paper]{ctexart}", tex)
        self.assertIn("\\includegraphics", tex)
        self.assertIn("\\toprule", tex)
        self.assertIn("\\midrule", tex)
        self.assertIn("\\bottomrule", tex)
        self.assertIn("\\label{fig:1}", tex)

        mcm_state = {
            **state,
            "contest_mode": "mcm",
            "problem_text": "MCM Problem C: Cold-Chain Hub Optimization",
        }
        mcm_tex = build_latex_document(mcm_state, ["figures/fig_1.png"])
        self.assertIn("\\documentclass[12pt,letterpaper]{article}", mcm_tex)
        self.assertIn("\\section{Introduction and Problem Restatement}", mcm_tex)
        self.assertIn("\\toprule", mcm_tex)
        mcm_md = build_markdown_document(mcm_state, ["figures/fig_1.png"])
        self.assertIn("## Summary", mcm_md)

        with tempfile.TemporaryDirectory() as td:
            zip_path = export_deliverable_bundle(state, export_dir=td)
            self.assertTrue(Path(zip_path).exists())
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("paper.md", names)
                self.assertIn("paper.tex", names)
                self.assertIn("paper.docx", names)
                self.assertIn("figures/fig_1.png", names)
                self.assertIn("figures/fig_2.png", names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
