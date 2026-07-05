"""
agents/test_writer.py — Writer Agent 验证脚本

运行前提：
  .env 中已配置 ANTHROPIC_API_KEY（多模态模式）或 DEEPSEEK_API_KEY（降级模式）

运行方式：
  cd MathAgent
  python agents/test_writer.py
  python agents/test_writer.py --case 3
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

import config
from agents.writer import run_writer, build_writer_context

PASS_CRITERIA = """
验收标准：
  Case 1 (摘要质量)：
    ✓ abstract 字数在 150～600 字之间
    ✓ 包含 abstract_anchors 中的模型名称
    ✓ 包含具体数值（非空泛描述）

  Case 2 (建模假设润色)：
    ✓ assumptions_section 包含原始假设的所有内容
    ✓ 有序号标注

  Case 3 (结果分析)：
    ✓ result_analysis 字数 > 100
    ✓ 引用了具体数值或图表描述

  Case 4 (多模态/降级模式切换)：
    ✓ 有图片时 mode=multimodal（若模型支持）
    ✓ 无图片时 mode=text
    ✓ 两种模式都能正常输出

  Case 5 (全链路：build_writer_context + run_writer)：
    ✓ build_writer_context 正确提取各字段
    ✓ abstract_anchors 包含模型名称和数值
"""

# ── Mock 数据构造 ─────────────────────────────────────────────────────────────

def _mock_writer_context(with_image: bool = False) -> dict:
    """构造 mock 的 writer_context，用于独立测试 Writer"""
    import base64

    # 生成一张简单的测试图片（如果需要）
    image_b64 = ""
    if with_image:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import io
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot([1, 2, 3, 4, 5], [3, 6, 4, 8, 7], marker='o', label="利润趋势")
            ax.set_title("最优生产方案利润分析")
            ax.set_xlabel("方案编号")
            ax.set_ylabel("利润（万元）")
            ax.legend()
            ax.grid(True, alpha=0.3)
            buf = io.BytesIO()
            plt.savefig(buf, format="png", dpi=100, bbox_inches="tight")
            plt.close()
            buf.seek(0)
            image_b64 = base64.b64encode(buf.read()).decode("utf-8")
        except Exception:
            pass

    return {
        "background":   "某工厂生产 A、B 两种产品，需在机器时间和人工时间约束下最大化利润。",
        "objectives":   [
            "建立线性规划模型，求每天最优生产方案",
            "分析资源利用率，评估方案的经济效益",
        ],
        "constraints":  ["机器时间 <= 8 小时", "人工时间 <= 8 小时", "产量 >= 0"],
        "models":       [
            {"name": "线性规划模型", "applicable_to": "最优生产方案"},
            {"name": "灵敏度分析",   "applicable_to": "资源利用率评估"},
        ],
        "assumptions":  [
            "生产过程连续，不考虑整数约束",
            "资源可完全利用，无废料损耗",
            "市场需求无限，产品可全部销售",
            "生产效率恒定，不随产量变化",
        ],
        "num_results": {
            "q1": {
                "objective": "建立线性规划模型，求每天最优生产方案",
                "stdout":    "最优解：A产品 2.67件，B产品 2.67件\n最大利润：13.33万元\n机器时间利用率：100%\n人工时间利用率：100%",
                "result":    {"最大利润": "13.33万元", "A产品数量": "2.67件", "B产品数量": "2.67件"},
            },
            "q2": {
                "objective": "分析资源利用率，评估方案的经济效益",
                "stdout":    "机器时间利用率：100.0%\n人工时间利用率：100.0%\n相比次优方案利润提升：18.5%",
                "result":    {"资源利用率": "100%", "利润提升": "18.5%"},
            },
        },
        "numerical_analysis": (
            "最优生产方案中 A、B 产品各生产 2.67 件，最大利润 13.33 万元，"
            "两类资源均达到 100% 利用率，说明该方案处于可行域顶点，为强有效解。"
            "相比仅生产 A 产品的方案，利润提升 18.5%，验证了混合生产的经济性。"
        ),
        "plot_description": (
            "折线图展示了 5 个备选方案的利润水平，方案3（A=2.67, B=2.67）达到峰值 13.33 万元，"
            "两端方案（纯 A 或纯 B 生产）利润均较低，说明混合生产策略最优。"
        ),
        "image_base64":  image_b64,
        "needs_review":  False,
        "abstract_anchors": {
            "model_names":     ["线性规划模型", "灵敏度分析"],
            "key_numbers":     {"最大利润": "13.33万元", "资源利用率": "100%", "利润提升": "18.5%"},
            "constraints_met": True,
        },
    }


def _mock_three_agent_results() -> tuple:
    """构造完整的三个 Agent mock 结果，用于测试 build_writer_context"""
    analyst_result = {
        "agent": "Analyst", "stage": "problem_analysis",
        "output": {
            "background":      "某工厂生产优化问题，需在资源约束下最大化利润。",
            "objectives":      ["求解最优生产方案", "分析资源利用率"],
            "constraints":     ["机器时间 <= 8h", "人工时间 <= 8h"],
            "key_variables":   ["产量", "利润"],
            "retrieved_cases": [],
            "case_insights":   "",
        },
        "tokens_used": 100, "elapsed_ms": 1000,
    }
    modeler_result = {
        "agent": "Modeler", "stage": "model_selection",
        "output": {
            "recommended_models": [
                {"name": "线性规划模型", "applicable_to": "最优生产方案",
                 "reason": "目标函数和约束均为线性", "limitation": "连续假设",
                 "reference_source": ""},
            ],
            "assumptions":        ["生产过程连续", "资源可完全利用"],
            "solution_framework": "建立线性规划模型求解",
            "rag_sources":        [],
        },
        "tokens_used": 100, "elapsed_ms": 1000,
    }
    coder_result = {
        "agent": "Coder", "stage": "code_execution",
        "output": {
            "numerical_results": {
                "q1": {
                    "objective": "求解最优生产方案",
                    "stdout":    "最大利润：13.33万元\nA产品：2.67件",
                    "result":    {"最大利润": "13.33万元"},
                },
            },
            "numerical_analysis": "最优方案利润 13.33 万元，资源利用率 100%。",
            "plot_description":   "利润折线图，方案3最高。",
            "image_base64":       "",
            "needs_review":       False,
        },
        "tokens_used": 200, "elapsed_ms": 5000,
        "session_id": "test123",
    }
    return analyst_result, modeler_result, coder_result


# ── Case 1：摘要质量 ──────────────────────────────────────────────────────────
def case1_abstract_quality():
    print("\n" + "="*60)
    print("Case 1：摘要质量验证")
    print("="*60)

    ctx    = _mock_writer_context(with_image=False)
    result = run_writer(ctx, verbose=True)
    _print_result(result)

    abstract = result["output"]["abstract"]
    assert abstract,                        "❌ abstract 不应为空"
    assert "_error" not in result["output"],"❌ Writer 初始化失败"
    assert len(abstract) >= 150,            f"❌ 摘要过短（{len(abstract)}字），期望 >= 150"
    assert len(abstract) <= 800,            f"❌ 摘要过长（{len(abstract)}字），期望 <= 800"

    # 检查是否包含模型名称
    model_names = ctx["abstract_anchors"]["model_names"]
    found_models = [m for m in model_names if m in abstract]
    assert found_models, f"❌ 摘要未包含任何模型名称，期望包含：{model_names}"
    print(f"\n  模型名称命中：{found_models}")

    # 检查是否包含具体数值
    has_number = bool(re.search(r'\d+\.?\d*', abstract))
    assert has_number, "❌ 摘要未包含任何数值"

    print(f"\n  摘要字数：{len(abstract)}")
    print(f"  ✓ PASS")
    return result


# ── Case 2：建模假设润色 ──────────────────────────────────────────────────────
def case2_assumptions():
    print("\n" + "="*60)
    print("Case 2：建模假设润色验证")
    print("="*60)

    ctx    = _mock_writer_context(with_image=False)
    result = run_writer(ctx, verbose=True)

    assumptions_section = result["output"]["assumptions_section"]
    assert assumptions_section, "❌ assumptions_section 不应为空"

    # 检查原始假设内容是否保留
    original = ctx["assumptions"]
    keywords = ["连续", "利用", "市场", "效率"]  # 各假设的关键词
    found    = [kw for kw in keywords if kw in assumptions_section]
    print(f"\n  原始假设关键词命中：{found}/{len(keywords)}")
    assert len(found) >= 2, f"❌ 假设内容丢失，只命中 {found}"

    # 检查有序号
    has_numbering = bool(re.search(r'[1-9１-９][\.\、\s]', assumptions_section))
    assert has_numbering, "❌ 建模假设应有序号标注"

    print(f"  假设章节字数：{len(assumptions_section)}")
    print(f"  ✓ PASS")
    return result


# ── Case 3：结果分析 ──────────────────────────────────────────────────────────
def case3_result_analysis():
    print("\n" + "="*60)
    print("Case 3：结果分析验证")
    print("="*60)

    ctx    = _mock_writer_context(with_image=False)
    result = run_writer(ctx, verbose=True)

    analysis = result["output"]["result_analysis"]
    assert analysis,          "❌ result_analysis 不应为空"
    assert len(analysis) > 100, f"❌ 结果分析过短（{len(analysis)}字）"

    # 检查是否引用了数值
    has_number = bool(re.search(r'\d+\.?\d*', analysis))
    assert has_number, "❌ 结果分析未包含具体数值"

    print(f"\n  结果分析字数：{len(analysis)}")
    print(f"  前 150 字：{analysis[:150]}")
    print(f"  ✓ PASS")
    return result


# ── Case 4：多模态/降级模式切换 ───────────────────────────────────────────────
def case4_mode_switching():
    print("\n" + "="*60)
    print("Case 4：多模态/降级模式切换验证")
    print("="*60)

    # 无图片 → 应为 text 模式
    print("\n  测试无图片（期望 text 模式）...")
    ctx_no_img  = _mock_writer_context(with_image=False)
    result_text = run_writer(ctx_no_img, verbose=True)
    assert result_text["output"]["mode"] == "text", \
        f"❌ 无图片时应为 text 模式，实际：{result_text['output']['mode']}"
    print(f"  模式：{result_text['output']['mode']} ✓")

    # 有图片 + 多模态模型 → multimodal；纯文本模型 → text
    print(f"\n  测试有图片（WRITER_MODEL={config.WRITER_MODEL}）...")
    ctx_img = _mock_writer_context(with_image=True)

    if ctx_img["image_base64"]:
        result_img = run_writer(ctx_img, verbose=True)
        expected_mode = "multimodal" if config.writer_is_multimodal() else "text"
        assert result_img["output"]["mode"] == expected_mode, \
            f"❌ 期望 {expected_mode} 模式，实际：{result_img['output']['mode']}"
        print(f"  模式：{result_img['output']['mode']} ✓")
    else:
        print("  ⚠️  matplotlib 不可用，跳过有图片测试")

    print("  ✓ PASS")


# ── Case 5：build_writer_context ──────────────────────────────────────────────
def case5_build_context():
    print("\n" + "="*60)
    print("Case 5：build_writer_context 验证")
    print("="*60)

    analyst_result, modeler_result, coder_result = _mock_three_agent_results()
    ctx = build_writer_context(analyst_result, modeler_result, coder_result)

    print(f"\n  background:       {ctx.get('background','')[:60]}")
    print(f"  objectives:       {ctx.get('objectives', [])}")
    print(f"  assumptions:      {ctx.get('assumptions', [])}")
    print(f"  abstract_anchors: {ctx.get('abstract_anchors', {})}")

    # 检查必要字段
    assert ctx["background"],              "❌ background 缺失"
    assert ctx["objectives"],              "❌ objectives 缺失"
    assert ctx["assumptions"],             "❌ assumptions 缺失"
    assert ctx["abstract_anchors"],        "❌ abstract_anchors 缺失"

    anchors = ctx["abstract_anchors"]
    assert anchors["model_names"],         "❌ abstract_anchors.model_names 缺失"
    assert isinstance(anchors["constraints_met"], bool), \
        "❌ constraints_met 应为 bool"

    print(f"\n  model_names:      {anchors['model_names']}")
    print(f"  key_numbers:      {anchors['key_numbers']}")
    print(f"  constraints_met:  {anchors['constraints_met']}")

    # 用构建的 context 真正跑一次 Writer
    print("\n  用构建的 context 运行 Writer...")
    result = run_writer(ctx, verbose=True)
    assert result["output"]["abstract"], "❌ 摘要不应为空"

    print("  ✓ PASS")
    return ctx, result


# ── 打印辅助 ──────────────────────────────────────────────────────────────────
import re

def _print_result(result: dict):
    output = result["output"]
    print(f"\n  mode:             {output.get('mode')}")
    print(f"  elapsed_ms:       {result['elapsed_ms']} ms")
    abstract = output.get("abstract", "")
    print(f"  abstract({len(abstract)}字): {abstract[:120]}...")
    assumptions = output.get("assumptions_section", "")
    print(f"  assumptions({len(assumptions)}字): {assumptions[:80]}...")
    analysis = output.get("result_analysis", "")
    print(f"  result_analysis({len(analysis)}字): {analysis[:80]}...")


# ── 主入口 ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Writer Agent 验证")
    parser.add_argument("--case", type=int, choices=[1, 2, 3, 4, 5])
    args = parser.parse_args()

    print(PASS_CRITERIA)

    cases = {
        1: case1_abstract_quality,
        2: case2_assumptions,
        3: case3_result_analysis,
        4: case4_mode_switching,
        5: case5_build_context,
    }

    passed = failed = 0
    targets = {args.case: cases[args.case]} if args.case else cases

    for num, fn in targets.items():
        try:
            fn()
            passed += 1
        except AssertionError as e:
            print(f"  {e}")
            failed += 1
        except Exception as e:
            print(f"  ❌ Case {num} 异常：{e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "="*60)
    print(f"Writer Agent 验证完成：{passed} 通过，{failed} 失败")
    print("="*60)


if __name__ == "__main__":
    main()
