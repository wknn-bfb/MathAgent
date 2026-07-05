"""
rag/test_retrieval.py — Phase 1 验证脚本

运行前提：
  1. data/problems/ 和 data/papers/ 下已放入 PDF
  2. 已执行：python rag/ingest.py

运行方式：
  cd MathAgent
  python rag/test_retrieval.py              # 跑全部测试
  python rag/test_retrieval.py --case 1     # 只跑指定 case
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag.retriever import (
    COLLECTION_PAPERS,
    COLLECTION_PROBLEMS,
    hybrid_retrieve,
    multi_query_retrieve,
    print_hits,
    get_collection,
    _load_bm25,
)


# ── 验收标准说明 ─────────────────────────────────────────────────────────────
PASS_CRITERIA = """
验收标准：
  Case 1 (Multi-Query)：
    ✓ 返回结果来自 2 个以上不同的历史赛题（source 字段各不相同）
    ✓ 说明多查询合并去重机制生效

  Case 2 (Hybrid Search - 术语查询)：
    ✓ 返回片段中包含"层次分析法"、"AHP"或"权重"等关键词
    ✓ 说明 BM25 关键词匹配对术语命中有效

  Case 3 (Hybrid Search vs 纯向量对比)：
    ✓ Hybrid 排名前 3 与纯向量排名前 3 存在差异
    ✓ 说明 BM25 影响了融合排序结果

  Case 4 (赛题库 Multi-Query)：
    ✓ 不同小问返回了不同的历史赛题片段
    ✓ 说明 Multi-Query 扩大了检索覆盖面
"""


# ── 测试用例 ─────────────────────────────────────────────────────────────────

def check_db_status():
    """检查数据库状态，入库前先确认"""
    print("\n📊 数据库状态检查")
    print("-" * 40)
    try:
        pc = get_collection(COLLECTION_PROBLEMS)
        pp = get_collection(COLLECTION_PAPERS)
        print(f"  赛题库 [{COLLECTION_PROBLEMS}]：{pc.count()} 条记录")
        print(f"  论文库 [{COLLECTION_PAPERS}]：{pp.count()} 条记录")
    except Exception as e:
        print(f"  ❌ ChromaDB 访问失败：{e}")
        return False

    try:
        bm25 = _load_bm25()
        print(f"  BM25 赛题索引：{len(bm25['problems']['corpus'])} 条")
        print(f"  BM25 论文索引：{len(bm25['papers']['corpus'])} 条")
    except FileNotFoundError as e:
        print(f"  ❌ {e}")
        return False

    return True


def case1_multi_query_coverage():
    """
    Case 1：Multi-Query 覆盖验证
    模拟 2021A 题的三个小问目标，验证不同小问能命中不同历史赛题
    """
    print("\n" + "="*60)
    print("Case 1：Multi-Query 覆盖验证（赛题库）")
    print("="*60)

    # 模拟 2021A 题《'FAST'主动反射面的形状调节》的三个小问
    objectives = [
        "建立抛物面反射面顶点坐标的数学模型",
        "确定各促动器的伸缩量使抛物面与理想抛物面吻合",
        "在多种观测角度下求最优调节方案",
    ]

    print(f"\n输入小问目标（{len(objectives)} 个）：")
    for i, obj in enumerate(objectives, 1):
        print(f"  {i}. {obj}")

    hits = multi_query_retrieve(objectives, COLLECTION_PROBLEMS)
    print_hits(hits, "Multi-Query 检索结果（赛题库）")

    # 验收检查
    sources = [h["metadata"]["source"] for h in hits]
    unique_sources = set(sources)
    print(f"\n✅ 命中来源：{sorted(unique_sources)}")
    if len(unique_sources) >= 2:
        print(f"  ✓ PASS：命中 {len(unique_sources)} 个不同赛题，多查询合并有效")
    else:
        print(f"  ⚠️  命中来源较少（{len(unique_sources)} 个），可能数据量不足或相似度过低")

    return hits


def case2_hybrid_term_matching():
    """
    Case 2：Hybrid Search 术语匹配验证
    测试数学术语的关键词精准命中能力
    """
    print("\n" + "="*60)
    print("Case 2：Hybrid Search 术语匹配验证（论文库）")
    print("="*60)

    queries = [
        "层次分析法",
        "整数规划 约束条件",
        "数值求解 龙格库塔",
    ]

    all_hits = []
    for q in queries:
        print(f"\n查询：「{q}」")
        hits = hybrid_retrieve(q, COLLECTION_PAPERS)
        print_hits(hits, f"Hybrid 检索结果")
        all_hits.append((q, hits))

        # 检查是否命中术语
        keywords = q.split()
        hit_texts = " ".join(h["text"] for h in hits[:3])
        matched = [kw for kw in keywords if kw in hit_texts]
        if matched:
            print(f"  ✓ PASS：关键词 {matched} 在 Top-3 结果中有命中")
        else:
            print(f"  ⚠️  关键词未在 Top-3 命中，可能论文库中无相关内容")

    return all_hits


def case3_hybrid_vs_vector():
    """
    Case 3：Hybrid vs 纯向量 对比验证
    同一个查询，比较两种检索方式的排名差异
    """
    print("\n" + "="*60)
    print("Case 3：Hybrid Search vs 纯向量检索 对比")
    print("="*60)

    from rag.retriever import _vector_search

    query = "灰色预测 GM(1,1) 模型建立"
    print(f"\n查询：「{query}」")

    vec_hits    = _vector_search(query, COLLECTION_PAPERS, top_k=5)
    hybrid_hits = hybrid_retrieve(query, COLLECTION_PAPERS)

    print("\n── 纯向量检索 Top-5 ──")
    for i, h in enumerate(vec_hits[:5], 1):
        print(f"  [{i}] {h['metadata']['source']}  sim={h['score']:.4f}  "
              f"{h['text'][:60]}...")

    print("\n── Hybrid 检索 Top-5 ──")
    for i, h in enumerate(hybrid_hits[:5], 1):
        print(f"  [{i}] {h['metadata']['source']}  rrf={h['rrf_score']:.4f}  "
              f"{h['text'][:60]}...")

    # 比较 Top-3 是否有差异
    vec_top3    = {_src(h) for h in vec_hits[:3]}
    hybrid_top3 = {_src(h) for h in hybrid_hits[:3]}
    diff = vec_top3.symmetric_difference(hybrid_top3)

    if diff:
        print(f"\n  ✓ PASS：Top-3 存在差异，BM25 影响了排序结果：{diff}")
    else:
        print(f"\n  ⚠️  Top-3 完全一致，可能查询词向量化已足够精准，或数据量不足")


def case4_multi_query_diversity():
    """
    Case 4：Multi-Query 多样性验证
    验证不同小问确实返回了不同片段（而非全部相同）
    """
    print("\n" + "="*60)
    print("Case 4：Multi-Query 各小问独立命中验证")
    print("="*60)

    # 模拟 2021A 题《'FAST'主动反射面的形状调节》的三个小问
    objectives = [
        "建立抛物面反射面顶点坐标的数学模型",
        "确定各促动器的伸缩量使抛物面与理想抛物面吻合",
        "在多种观测角度下求最优调节方案",
    ]

    print("\n分别检索各小问：")
    per_query_sources = []
    for obj in objectives:
        hits = multi_query_retrieve([obj], COLLECTION_PROBLEMS)
        sources = {h["metadata"]["source"] for h in hits}
        per_query_sources.append(sources)
        print(f"  「{obj}」→ 命中：{sorted(sources)}")

    # 合并检索
    combined_hits = multi_query_retrieve(objectives, COLLECTION_PROBLEMS)
    combined_sources = {h["metadata"]["source"] for h in combined_hits}
    union_sources    = per_query_sources[0] | per_query_sources[1]

    print(f"\n  单独检索并集：{sorted(union_sources)}")
    print(f"  Multi-Query 合并：{sorted(combined_sources)}")

    if combined_sources >= union_sources:
        print(f"  ✓ PASS：Multi-Query 覆盖了各小问的命中来源，去重合并正常")
    else:
        print(f"  ⚠️  Multi-Query 合并结果少于并集，检查去重逻辑")


def _src(hit: dict) -> str:
    return hit["metadata"].get("source", "") + hit["text"][:20]


# ── 主入口 ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 1 检索验证")
    parser.add_argument("--case", type=int, choices=[1, 2, 3, 4],
                        help="只运行指定 case（默认全部）")
    args = parser.parse_args()

    print(PASS_CRITERIA)

    # 先检查数据库状态
    if not check_db_status():
        print("\n❌ 数据库未就绪，请先运行：python rag/ingest.py")
        sys.exit(1)

    cases = {
        1: case1_multi_query_coverage,
        2: case2_hybrid_term_matching,
        3: case3_hybrid_vs_vector,
        4: case4_multi_query_diversity,
    }

    if args.case:
        cases[args.case]()
    else:
        for fn in cases.values():
            try:
                fn()
            except Exception as e:
                print(f"\n❌ Case 运行出错：{e}")
                import traceback
                traceback.print_exc()

    print("\n\n" + "="*60)
    print("Phase 1 验证完成，请根据上方输出人工判断检索质量")
    print("="*60)


if __name__ == "__main__":
    main()
