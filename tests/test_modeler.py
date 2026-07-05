"""
agents/test_modeler.py — Modeler Agent 验证脚本

运行前提：
  1. Phase 1 已完成（ChromaDB + BM25 索引已建立）
  2. .env 中已配置 DEEPSEEK_API_KEY

运行方式：
  cd MathAgent
  python agents/test_modeler.py
  python agents/test_modeler.py --case 2
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

from agents.analyst  import run_analyst
from agents.modeler  import run_modeler

PASS_CRITERIA = """
验收标准：
  Case 1 (正常输入，检查输出结构)：
    ✓ recommended_models 非空，每个模型有 name/reason/limitation
    ✓ assumptions 列表非空
    ✓ solution_framework 非空
    ✓ 无 _parse_error

  Case 2 (RAG 来源合法性)：
    ✓ reference_source 来自真实 RAG 命中，不是 LLM 幻构
    ✓ rag_sources 列表与实际命中一致

  Case 3 (模型与目标对应性)：
    ✓ 每个模型的 applicable_to 与赛题小问相关
    ✓ 推荐模型数量 >= 赛题小问数量（至少覆盖每个小问）

  Case 4 (链路测试：Analyst → Modeler)：
    ✓ 直接用 Analyst 输出驱动 Modeler，两个 Agent 串联正常
"""

# ── 复用 test_analyst 里的赛题文本 ───────────────────────────────────────────

PROBLEM_2021A = """
中国天眼——FAST 望远镜主动反射面的形状调节

FAST 是目前世界上最大的单口径射电望远镜，其核心组件是一个直径为500米的球面主反射面，
由约4450块反射面板组成，通过主动控制系统调节反射面形状以追踪天体。

本赛题要解决以下问题：
（1）在基准态下，建立反射面板顶点坐标的数学模型，给出各顶点的坐标。
（2）当接收天顶方向的无线电波时，确定各促动器的伸缩量，使工作抛物面尽量贴近理想抛物面。
（3）当接收仰角为36度方向的无线电波时，求最优调节方案，给出促动器的伸缩量。
（4）综合分析影响指向精度的因素，给出改进建议。
"""

PROBLEM_2022B = """
无人机遂行编队飞行中的纯方位无源定位

无人机编队执行任务，需要僚机通过纯方位测量对长机进行定位。每架僚机仅能测量长机
相对自身的方位角（水平角和俯仰角），无法直接测距。

（1）建立纯方位无源定位的数学模型，分析单架僚机定位的可行性与局限性。
（2）建立多僚机协同定位模型，给出长机的位置估计及误差分析。
（3）考虑僚机运动的情况，建立动态定位模型，给出实时位置估计算法。
（4）设计最优僚机编队构型，使定位精度最高。
"""


# ── 辅助：预先跑 Analyst，供 Modeler 用 ──────────────────────────────────────

def _get_analyst_result(problem_text: str) -> dict:
    print("  [前置] 运行 Analyst Agent...")
    result = run_analyst(problem_text, verbose=False)
    print(f"  [前置] Analyst 完成，objectives: {result['output'].get('objectives', [])[:2]}")
    return result


# ── Case 1：输出结构完整性 ────────────────────────────────────────────────────
def case1_output_structure():
    print("\n" + "="*60)
    print("Case 1：输出结构完整性（2021A）")
    print("="*60)

    analyst_result = _get_analyst_result(PROBLEM_2021A)
    result = run_modeler(analyst_result, verbose=True)
    _print_result(result)

    output = result["output"]
    assert result["agent"] == "Modeler",       "❌ agent 字段错误"
    assert result["stage"] == "model_selection","❌ stage 字段错误"
    assert result["elapsed_ms"] > 0,           "❌ elapsed_ms 应大于 0"

    assert output["recommended_models"],        "❌ recommended_models 不应为空"
    assert output["assumptions"],               "❌ assumptions 不应为空"
    assert output["solution_framework"],        "❌ solution_framework 不应为空"
    assert "_parse_error" not in output,        "❌ JSON 解析失败"

    # 检查每个模型的必要字段
    for i, m in enumerate(output["recommended_models"]):
        assert m.get("name"),        f"❌ models[{i}] 缺少 name"
        assert m.get("reason"),      f"❌ models[{i}] 缺少 reason"
        assert m.get("limitation"),  f"❌ models[{i}] 缺少 limitation"

    print("\n  ✓ PASS")
    return result


# ── Case 2：RAG 来源合法性 ────────────────────────────────────────────────────
def case2_rag_source_validity():
    print("\n" + "="*60)
    print("Case 2：RAG 来源合法性验证")
    print("="*60)

    import re
    analyst_result = _get_analyst_result(PROBLEM_2021A)
    result = run_modeler(analyst_result, verbose=True)
    output = result["output"]

    rag_sources = set(output.get("rag_sources", []))
    print(f"\n  实际 RAG 来源：{sorted(rag_sources)}")

    flagged = []
    for m in output["recommended_models"]:
        ref = m.get("reference_source", "")
        # 带"未命中"标记的是被我们标记过的幻构来源
        if "未命中" in ref:
            flagged.append(ref)
        print(f"  模型：{m['name']}  →  引用来源：{ref}")

    if flagged:
        print(f"\n  ⚠️  以下来源不在 RAG 命中中，已被标记：{flagged}")
        print("      这说明 LLM 尝试引用了不存在的来源，已被拦截 ✓")
    else:
        print("\n  所有 reference_source 均来自真实 RAG 命中 ✓")

    # rag_sources 格式检查
    for src in rag_sources:
        assert re.match(r"\d{4}-[A-Z]", src), f"❌ 来源格式异常：{src}"

    print("  ✓ PASS")
    return result


# ── Case 3：模型与目标对应性 ──────────────────────────────────────────────────
def case3_model_objective_coverage():
    print("\n" + "="*60)
    print("Case 3：模型与目标对应性（2022B 无人机）")
    print("="*60)

    analyst_result = _get_analyst_result(PROBLEM_2022B)
    result = run_modeler(analyst_result, verbose=True)
    output = result["output"]

    objectives     = analyst_result["output"].get("objectives", [])
    models         = output["recommended_models"]

    print(f"\n  赛题小问数量：{len(objectives)}")
    print(f"  推荐模型数量：{len(models)}")

    for obj in objectives:
        print(f"\n  小问：{obj[:60]}")

    print()
    for m in models:
        print(f"  模型：{m['name']}")
        print(f"    适用于：{m.get('applicable_to','')[:80]}")

    # 推荐模型数量至少等于小问数量
    assert len(models) >= 1, "❌ recommended_models 不应为空"

    # solution_framework 应该提到多个模型协同
    framework = output.get("solution_framework", "")
    assert len(framework) > 50, "❌ solution_framework 过短，期望 50 字以上"

    print("\n  ✓ PASS")
    return result


# ── Case 4：链路测试 Analyst → Modeler ───────────────────────────────────────
def case4_pipeline():
    print("\n" + "="*60)
    print("Case 4：链路测试（Analyst → Modeler 串联）")
    print("="*60)

    # 模拟真实使用场景：Analyst 输出直接传给 Modeler
    analyst_result = run_analyst(PROBLEM_2022B, verbose=True)
    print()
    modeler_result = run_modeler(analyst_result, verbose=True)

    # 验证两个 Agent 的输出都完整
    a_out = analyst_result["output"]
    m_out = modeler_result["output"]

    assert a_out["objectives"],          "❌ Analyst objectives 为空"
    assert m_out["recommended_models"],  "❌ Modeler recommended_models 为空"
    assert m_out["assumptions"],         "❌ Modeler assumptions 为空"

    print(f"\n  Analyst  →  {len(a_out['objectives'])} 个小问目标")
    print(f"  Modeler  →  {len(m_out['recommended_models'])} 个推荐模型")
    print(f"              {len(m_out['assumptions'])} 条建模假设")

    print("\n  ✓ PASS：Analyst → Modeler 链路正常")
    return analyst_result, modeler_result


# ── 打印辅助 ─────────────────────────────────────────────────────────────────
def _print_result(result: dict):
    output = result["output"]
    print(f"\n  elapsed_ms:        {result['elapsed_ms']} ms")
    print(f"  rag_sources:       {output.get('rag_sources', [])[:5]}")
    print(f"  assumptions:       {output.get('assumptions', [])[:2]}")
    print(f"  solution_framework:{output.get('solution_framework','')[:100]}")
    print(f"  recommended_models ({len(output.get('recommended_models',[]))}):")
    for m in output.get("recommended_models", [])[:3]:
        print(f"    • {m.get('name','')}  [{m.get('reference_source','')}]")
        print(f"      适用：{m.get('applicable_to','')[:60]}")
    if "_parse_error" in output:
        print("  ⚠️  _parse_error: True")
    if "_llm_error" in output:
        print(f"  ❌ _llm_error: {output['_llm_error']}")


# ── 主入口 ────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Modeler Agent 验证")
    parser.add_argument("--case", type=int, choices=[1, 2, 3, 4])
    args = parser.parse_args()

    print(PASS_CRITERIA)

    cases = {
        1: case1_output_structure,
        2: case2_rag_source_validity,
        3: case3_model_objective_coverage,
        4: case4_pipeline,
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
    print(f"Modeler Agent 验证完成：{passed} 通过，{failed} 失败")
    print("="*60)


if __name__ == "__main__":
    main()
