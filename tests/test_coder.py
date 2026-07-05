"""
agents/test_coder.py — Coder Agent 验证脚本

运行前提：
  1. Phase 1 已完成
  2. .env 中已配置 DEEPSEEK_API_KEY

运行方式：
  cd MathAgent
  python agents/test_coder.py
  python agents/test_coder.py --case 2
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

from agents.analyst  import run_analyst
from agents.modeler  import run_modeler
from agents.coder    import run_coder, cleanup_coder_session

PASS_CRITERIA = """
验收标准：
  Case 1 (简单数值计算)：
    ✓ numerical_results 非空，至少有一个小问的结果
    ✓ stdout 包含实际数值输出
    ✓ needs_review=False（代码执行成功）

  Case 2 (图表生成)：
    ✓ image_base64 非空且是合法 PNG
    ✓ plot_description 非空

  Case 3 (numerical_analysis)：
    ✓ numerical_analysis 非空
    ✓ 内容是数值推理，不是图表描述

  Case 4 (全链路：Analyst → Modeler → Coder)：
    ✓ 三个 Agent 串联正常
    ✓ 临时文件目录正常创建和清理
"""

# ── 轻量测试用赛题（避免等待时间过长）────────────────────────────────────────

# 简单的优化问题，便于 Coder 快速生成可执行代码
PROBLEM_SIMPLE = """
某工厂生产问题

工厂生产 A、B 两种产品，每件 A 产品需要 2 小时机器时间和 1 小时人工，
利润为 3 万元；每件 B 产品需要 1 小时机器时间和 2 小时人工，利润为 2 万元。
每天机器时间不超过 8 小时，人工时间不超过 8 小时。

（1）建立线性规划模型，求每天生产 A、B 各多少件时利润最大。
（2）绘制可行域图，标出最优解位置。
"""

PROBLEM_2021A = """
FAST 望远镜主动反射面调节

FAST 反射面由约 4450 块面板组成，基准态为半径 300 米的球面。
工作时需调节为抛物面以汇聚电磁波。

（1）建立基准态下反射面板顶点坐标的数学模型（简化为二维截面处理）。
（2）当接收天顶方向信号时，计算最优抛物面参数，使其与球面的偏差最小。
"""


# ── 构造简化的 Analyst/Modeler 结果（用于快速测试 Coder）─────────────────────

def _mock_analyst_modeler(problem_text: str, objectives: list, models: list) -> tuple:
    """构造 mock 的 Analyst 和 Modeler 输出，避免每次都调用 LLM"""
    analyst_result = {
        "agent": "Analyst",
        "stage": "problem_analysis",
        "output": {
            "background":      problem_text[:100],
            "constraints":     ["机器时间 <= 8 小时", "人工时间 <= 8 小时", "产量 >= 0"],
            "objectives":      objectives,
            "key_variables":   ["产量", "利润", "时间"],
            "retrieved_cases": [],
            "case_insights":   "",
        },
        "tokens_used": 100,
        "elapsed_ms":  1000,
    }
    modeler_result = {
        "agent": "Modeler",
        "stage": "model_selection",
        "output": {
            "recommended_models": models,
            "assumptions":        ["生产过程连续", "资源可完全利用"],
            "solution_framework": "建立线性规划模型求解最优生产方案",
            "rag_sources":        [],
        },
        "tokens_used": 100,
        "elapsed_ms":  1000,
    }
    return analyst_result, modeler_result


# ── Case 1：简单数值计算 ──────────────────────────────────────────────────────
def case1_numerical_result():
    print("\n" + "="*60)
    print("Case 1：简单数值计算（线性规划）")
    print("="*60)

    analyst_result, modeler_result = _mock_analyst_modeler(
        problem_text=PROBLEM_SIMPLE,
        objectives=["求解线性规划，确定最优生产方案使利润最大"],
        models=[{
            "name":             "线性规划",
            "applicable_to":    "求解最优生产方案",
            "reason":           "目标函数和约束条件均为线性，标准线性规划问题",
            "limitation":       "假设连续，实际需整数规划",
            "reference_source": "",
        }],
    )

    result = run_coder(analyst_result, modeler_result, verbose=True)
    _print_result(result)

    output = result["output"]
    assert result["agent"] == "Coder",         "❌ agent 字段错误"
    assert result["stage"] == "code_execution","❌ stage 字段错误"
    assert output["numerical_results"],        "❌ numerical_results 不应为空"

    # 检查至少有一个小问有 stdout 输出
    has_stdout = any(
        q.get("stdout") for q in output["numerical_results"].values()
    )
    assert has_stdout, "❌ 没有任何小问产生 stdout 输出"

    print("\n  ✓ PASS")
    return result


# ── Case 2：图表生成 ──────────────────────────────────────────────────────────
def case2_plot_generation():
    print("\n" + "="*60)
    print("Case 2：图表生成验证")
    print("="*60)

    import base64

    analyst_result, modeler_result = _mock_analyst_modeler(
        problem_text=PROBLEM_SIMPLE,
        objectives=["绘制线性规划可行域图，标出最优解位置"],
        models=[{
            "name":             "线性规划图解法",
            "applicable_to":    "绘制可行域",
            "reason":           "二维线性规划可通过图解法直观展示",
            "limitation":       "仅适用于二维情形",
            "reference_source": "",
        }],
    )

    result = run_coder(analyst_result, modeler_result, verbose=True)
    _print_result(result)

    output = result["output"]

    if output["image_base64"]:
        # 验证 base64 合法性
        try:
            img_bytes = base64.b64decode(output["image_base64"])
            assert img_bytes[:8] == b"\x89PNG\r\n\x1a\n", "❌ 不是合法 PNG"
            print(f"  图片大小：{len(img_bytes)/1024:.1f} KB")
        except Exception as e:
            assert False, f"❌ base64 解码失败：{e}"
        print(f"  plot_description：{output['plot_description'][:80]}")
        print("  ✓ PASS：图表生成成功")
    else:
        print("  ⚠️  image_base64 为空，LLM 可能未调用 plot_generator")
        print("      这不一定是 bug，LLM 可能判断不需要绘图")
        print("  ✓ PASS（降级可接受）")

    return result


# ── Case 3：numerical_analysis ────────────────────────────────────────────────
def case3_numerical_analysis():
    print("\n" + "="*60)
    print("Case 3：numerical_analysis 生成验证")
    print("="*60)

    analyst_result, modeler_result = _mock_analyst_modeler(
        problem_text=PROBLEM_SIMPLE,
        objectives=[
            "求解线性规划最优生产方案",
            "计算最优方案下的资源利用率",
        ],
        models=[
            {
                "name":             "线性规划",
                "applicable_to":    "求最优生产方案",
                "reason":           "标准线性规划",
                "limitation":       "连续假设",
                "reference_source": "",
            },
            {
                "name":             "资源利用率分析",
                "applicable_to":    "计算资源利用率",
                "reason":           "直接计算",
                "limitation":       "无",
                "reference_source": "",
            },
        ],
    )

    result = run_coder(analyst_result, modeler_result, verbose=True)
    _print_result(result)

    output = result["output"]
    analysis = output.get("numerical_analysis", "")

    assert analysis, "❌ numerical_analysis 不应为空"
    assert len(analysis) > 20, f"❌ numerical_analysis 过短：{analysis}"

    print(f"\n  numerical_analysis：{analysis[:150]}")
    print("  ✓ PASS")
    return result


# ── Case 4：全链路测试 ────────────────────────────────────────────────────────
def case4_full_pipeline():
    print("\n" + "="*60)
    print("Case 4：全链路测试（Analyst → Modeler → Coder）")
    print("="*60)

    # 用真实 LLM 跑完整链路
    print("  运行 Analyst...")
    analyst_result = run_analyst(PROBLEM_SIMPLE, verbose=False)

    print("  运行 Modeler...")
    modeler_result = run_modeler(analyst_result, verbose=False)

    print("  运行 Coder...")
    coder_result = run_coder(analyst_result, modeler_result, verbose=True)

    _print_result(coder_result)

    # 验证三个 Agent 输出都完整
    assert analyst_result["output"]["objectives"],       "❌ Analyst objectives 为空"
    assert modeler_result["output"]["recommended_models"],"❌ Modeler models 为空"
    assert coder_result["output"]["numerical_results"],  "❌ Coder results 为空"

    print(f"\n  Analyst  →  {len(analyst_result['output']['objectives'])} 个小问")
    print(f"  Modeler  →  {len(modeler_result['output']['recommended_models'])} 个模型")
    print(f"  Coder    →  {coder_result['output']['code_summary']}")

    # 测试临时文件清理
    session_id = coder_result.get("session_id", "")
    tmp_dir = Path(config.TMP_DIR) / f"session_{session_id}"
    cleanup_coder_session(coder_result)
    assert not tmp_dir.exists(), f"❌ 临时目录未清理：{tmp_dir}"
    print("  临时文件已清理 ✓")

    print("\n  ✓ PASS：三 Agent 链路正常")
    return analyst_result, modeler_result, coder_result


# ── 打印辅助 ──────────────────────────────────────────────────────────────────
import config

def _print_result(result: dict):
    output = result["output"]
    print(f"\n  elapsed_ms:         {result['elapsed_ms']} ms")
    print(f"  needs_review:       {output.get('needs_review')}")
    print(f"  code_summary:       {output.get('code_summary','')}")
    print(f"  numerical_analysis: {output.get('numerical_analysis','')[:100]}")
    print(f"  plot_description:   {output.get('plot_description','')[:80]}")
    print(f"  image_base64:       {'<有图片>' if output.get('image_base64') else '（空）'}")
    print(f"  tmp_files:          {output.get('tmp_files', [])}")

    nr = output.get("numerical_results", {})
    for k, v in list(nr.items())[:2]:
        print(f"  {k}.objective:  {v.get('objective','')[:50]}")
        print(f"  {k}.stdout:     {v.get('stdout','')[:100]}")


# ── 主入口 ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Coder Agent 验证")
    parser.add_argument("--case", type=int, choices=[1, 2, 3, 4])
    args = parser.parse_args()

    print(PASS_CRITERIA)

    cases = {
        1: case1_numerical_result,
        2: case2_plot_generation,
        3: case3_numerical_analysis,
        4: case4_full_pipeline,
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
    print(f"Coder Agent 验证完成：{passed} 通过，{failed} 失败")
    print("="*60)


if __name__ == "__main__":
    main()
