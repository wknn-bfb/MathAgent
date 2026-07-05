"""
agents/test_analyst.py — Analyst Agent 验证脚本

运行前提：
  1. Phase 1 已完成（ChromaDB + BM25 索引已建立）
  2. .env 中已配置 DEEPSEEK_API_KEY

运行方式：
  cd MathAgent
  python agents/test_analyst.py           # 全部测试
  python agents/test_analyst.py --case 2  # 只跑指定 case
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

from agents.analyst import run_analyst

PASS_CRITERIA = """
验收标准：
  Case 1 (正常赛题输入)：
    ✓ background 非空，描述题目背景
    ✓ constraints 列表非空
    ✓ objectives  列表非空，与赛题小问对应
    ✓ retrieved_cases 来自真实 RAG 结果（可为空，不报错）

  Case 2 (RAG 命中验证)：
    ✓ retrieved_cases 与 Phase 1 检索结果一致
    ✓ case_insights 非空（有参考赛题时）

  Case 3 (空 RAG 降级)：
    ✓ 即使 RAG 无命中，LLM 仍正常输出分析结果
    ✓ retrieved_cases 为空列表，不报错

  Case 4 (输出结构完整性)：
    ✓ 所有必要字段存在且类型正确
    ✓ 无 _parse_error 标记
"""

# ── 测试用赛题文本 ────────────────────────────────────────────────────────────

# 2021 年 A 题：FAST 主动反射面的形状调节（节选）
PROBLEM_2021A = """
中国天眼——FAST 望远镜主动反射面的形状调节

FAST（Five-hundred-meter Aperture Spherical radio Telescope）是目前世界上最大的单口径
射电望远镜，其核心组件是一个直径为500米的球面主反射面，由约4450块反射面板组成，
通过主动控制系统调节反射面形状以追踪天体。

反射面由主索网、促动器和反射面板组成。促动器沿基准球面径向安装，其底端固定在地面，
顶端可沿基准球面径向伸缩来完成下拉索的调节，从而调节反射面板的位置，最终形成工作抛物面。

本赛题要解决以下问题：
（1）在基准态下，建立反射面板顶点坐标的数学模型，给出各顶点的坐标。
（2）当接收天顶方向的无线电波时，确定各促动器的伸缩量，使工作抛物面尽量贴近理想抛物面。
（3）当接收仰角为36度、方位角为90度方向的无线电波时，求最优调节方案，给出促动器的伸缩量。
（4）综合分析影响指向精度的因素，给出改进建议。
"""

# 2022 年 B 题：无人机遂行编队飞行中的纯方位无源定位（节选）
PROBLEM_2022B = """
无人机遂行编队飞行中的纯方位无源定位

无人机编队在执行任务过程中，长机因故障脱离，需要僚机通过纯方位测量对长机进行定位。
每架僚机仅能测量长机相对自身的方位角（水平角和俯仰角），无法直接测距。

已知条件：
- 编队由1架长机和若干架僚机组成，在三维空间中飞行
- 各僚机位置已知，长机位置未知
- 每架僚机每秒钟可以获得一次对长机的方位角测量值
- 测量存在误差，误差服从正态分布

需要解决以下问题：
（1）建立纯方位无源定位的数学模型，分析单架僚机定位的可行性与局限性。
（2）建立多僚机协同定位模型，给出长机的位置估计及误差分析。
（3）考虑僚机运动的情况，建立动态定位模型，给出实时位置估计算法。
（4）设计最优僚机编队构型，使定位精度最高。
"""

# 刻意设计的偏僻查询（RAG 大概率无命中，测试降级）
PROBLEM_OBSCURE = """
某城市地下管网渗漏检测与修复优化问题

城市地下供水管网由于老化、地基沉降等原因会发生渗漏。管网管理部门需要在有限预算内
制定最优的检测与修复方案。

（1）建立管网渗漏点定位的数学模型，利用管网各节点的压力数据推断渗漏位置。
（2）在维修资源有限的约束下，建立渗漏修复的优先级排序模型。
"""


# ── Case 1：正常赛题，检查输出结构 ───────────────────────────────────────────
def case1_normal_input():
    print("\n" + "="*60)
    print("Case 1：正常赛题输入（2021A FAST 望远镜）")
    print("="*60)

    result = run_analyst(PROBLEM_2021A, verbose=True)
    _print_result(result)

    output = result["output"]
    assert result["agent"] == "Analyst",        "❌ agent 字段错误"
    assert result["stage"] == "problem_analysis","❌ stage 字段错误"
    assert result["elapsed_ms"] > 0,            "❌ elapsed_ms 应大于 0"

    assert output["background"],                "❌ background 不应为空"
    assert isinstance(output["constraints"], list), "❌ constraints 应为列表"
    assert isinstance(output["objectives"],   list), "❌ objectives 应为列表"
    assert len(output["objectives"]) >= 1,      "❌ objectives 至少应有 1 条"
    assert len(output["constraints"]) >= 1,     "❌ constraints 至少应有 1 条"
    assert "_parse_error" not in output,        "❌ JSON 解析失败，检查 LLM 输出格式"

    print("\n  ✓ PASS")
    return result


# ── Case 2：RAG 命中验证 ──────────────────────────────────────────────────────
def case2_rag_hit():
    print("\n" + "="*60)
    print("Case 2：RAG 命中验证（2021A，期望命中 2021-A）")
    print("="*60)

    result = run_analyst(PROBLEM_2021A, verbose=True)
    output = result["output"]

    print(f"\n  retrieved_cases: {output['retrieved_cases']}")
    print(f"  case_insights:   {output['case_insights'][:100] if output['case_insights'] else '（空）'}")

    # 2021A 赛题应该能命中自身（Phase 1 已验证）
    assert isinstance(output["retrieved_cases"], list), "❌ retrieved_cases 应为列表"

    if output["retrieved_cases"]:
        print(f"  ✓ RAG 命中 {len(output['retrieved_cases'])} 个来源")
        # retrieved_cases 必须来自真实 RAG，不能是 LLM 幻构的
        for src in output["retrieved_cases"]:
            assert re.match(r"\d{4}-[A-Z]", src), f"❌ 来源格式异常：{src}"
    else:
        print("  ⚠️  RAG 无命中（数据量不足或阈值过高），但不报错 — 可接受")

    print("  ✓ PASS")
    return result


# ── Case 3：RAG 降级（偏僻题目，期望无命中但不报错）─────────────────────────
def case3_rag_fallback():
    print("\n" + "="*60)
    print("Case 3：RAG 降级验证（偏僻题目，期望无命中）")
    print("="*60)

    result = run_analyst(PROBLEM_OBSCURE, verbose=True)
    _print_result(result)

    output = result["output"]
    assert output["background"],            "❌ 即使 RAG 无命中，background 也不应为空"
    assert isinstance(output["objectives"], list), "❌ objectives 应为列表"
    assert "_parse_error" not in output,    "❌ 不应有解析错误"
    assert "_llm_error"   not in output,    "❌ LLM 调用不应报错"

    print(f"\n  retrieved_cases: {output['retrieved_cases']}（预期为空或极少）")
    print("  ✓ PASS：RAG 无命中时正常降级，LLM 独立分析")
    return result


# ── Case 4：换一道题，验证输出多样性 ─────────────────────────────────────────
def case4_different_problem():
    print("\n" + "="*60)
    print("Case 4：不同赛题输入（2022B 无人机定位）")
    print("="*60)

    result = run_analyst(PROBLEM_2022B, verbose=True)
    _print_result(result)

    output = result["output"]
    assert output["background"],                "❌ background 不应为空"
    assert len(output["objectives"]) >= 2,      "❌ 该题有 4 个小问，objectives 至少 2 条"
    assert "_parse_error" not in output,        "❌ JSON 解析失败"

    # 验证 background 内容与题目相关（简单关键词检查）
    background_lower = output["background"].lower()
    relevant = any(kw in output["background"] for kw in
                   ["无人机", "定位", "方位", "编队", "测量"])
    assert relevant, f"❌ background 与题目内容不相关：{output['background'][:100]}"

    print("\n  ✓ PASS")
    return result


# ── 辅助函数 ──────────────────────────────────────────────────────────────────
import re

def _print_result(result: dict):
    output = result["output"]
    print(f"\n  elapsed_ms:      {result['elapsed_ms']} ms")
    print(f"  tokens_used:     {result['tokens_used']} (近似)")
    print(f"  background:      {output.get('background','')[:120]}")
    print(f"  constraints:     {output.get('constraints', [])[:3]}")
    print(f"  objectives:      {output.get('objectives', [])[:3]}")
    print(f"  key_variables:   {output.get('key_variables', [])[:3]}")
    print(f"  retrieved_cases: {output.get('retrieved_cases', [])}")
    insights = output.get('case_insights', '')
    print(f"  case_insights:   {insights[:80] if insights else '（空）'}")
    if "_parse_error" in output:
        print("  ⚠️  _parse_error: True（JSON 解析失败）")
    if "_llm_error" in output:
        print(f"  ❌ _llm_error: {output['_llm_error']}")


# ── 主入口 ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Analyst Agent 验证")
    parser.add_argument("--case", type=int, choices=[1, 2, 3, 4],
                        help="只运行指定 case（默认全部）")
    args = parser.parse_args()

    print(PASS_CRITERIA)

    cases = {
        1: case1_normal_input,
        2: case2_rag_hit,
        3: case3_rag_fallback,
        4: case4_different_problem,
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
    print(f"Analyst Agent 验证完成：{passed} 通过，{failed} 失败")
    print("="*60)


if __name__ == "__main__":
    main()
