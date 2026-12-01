"""
agents/modeler.py — Modeler Agent

职责：
  1. 接收 Analyst Agent 的结构化输出
  2. Hybrid Search RAG 检索相关建模方法（论文库）
  3. 调用 LLM 推荐数学模型并论证
  4. 返回标准化 JSON

使用 LCEL Chain，流程完全确定。
关键约束：模型推荐必须引用 RAG 检索到的论文来源，禁止纯凭记忆推荐。
"""

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

import config
from rag.retriever import hybrid_retrieve, COLLECTION_PAPERS
from utils.llm_factory import create_chat_model, is_cancelled, track_usage, use_runtime_llm_config

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ── Prompt ───────────────────────────────────────────────────────────────────

MODELER_SYSTEM = """你是一位经验丰富的数学建模专家，擅长为 CUMCM 赛题选择合适的数学模型。
请基于赛题分析结果和参考论文方法，为每个求解目标推荐最合适的数学模型。

核心要求：
- 模型推荐必须引用参考论文中出现过的方法，不得纯凭记忆推荐
- 每个推荐模型必须说明适用理由和局限性
- 建模假设必须合理且可验证

输出要求：
- 仅输出 JSON，不要输出任何其他内容，不要使用 markdown 代码块
- 严格按照以下格式：
{{
  "recommended_models": [
    {{
      "name": "模型名称（如：层次分析法、整数规划、灰色预测）",
      "applicable_to": "适用于哪个小问（对应 objectives 中的描述）",
      "reason": "适用理由（2-3句话，需引用参考论文来源）",
      "limitation": "主要局限性（1-2句话）",
      "reference_source": "引用的论文来源（如：2018-C、2021-A，来自 RAG 结果）"
    }}
  ],
  "assumptions": [
    "建模假设1",
    "建模假设2"
  ],
  "solution_framework": "整体求解思路概述（3-5句话，说明各模型如何协同）"
}}"""

MODELER_HUMAN = """赛题分析结果：
背景：{background}
约束条件：{constraints}
求解目标：{objectives}
{feedback_block}
参考论文方法（RAG 检索结果，相似度由高到低）：
{rag_context}

请基于以上信息输出建模方案 JSON："""


# ── LLM 初始化 ────────────────────────────────────────────────────────────────

def _get_llm(llm_config: dict | None = None):
    return create_chat_model("modeler", runtime_cfg=llm_config)


# ── RAG 检索 ──────────────────────────────────────────────────────────────────

def _build_search_queries(analyst_output: dict) -> list[str]:
    """
    从 Analyst 输出中构建 Hybrid Search 查询词。
    策略：用每个求解目标 + 关键变量组合成查询，侧重术语精准匹配。
    """
    objectives    = analyst_output.get("objectives", [])
    key_variables = analyst_output.get("key_variables", [])
    background    = analyst_output.get("background", "")

    queries = []

    # 每个小问目标作为一个查询
    queries.extend(objectives)

    # 关键变量拼成一个查询（术语匹配，BM25 更精准）
    if key_variables:
        queries.append(" ".join(key_variables[:4]))

    # 背景领域关键词（取前 50 字，避免过长）
    if background:
        queries.append(background[:50])

    return queries[:5]  # 最多 5 个查询，控制检索开销


def _run_hybrid_search(queries: list[str]) -> list[dict]:
    """
    对每个查询执行 Hybrid Search，合并去重，按 rrf_score 排序。
    """
    seen: set[str] = set()
    all_hits: list[dict] = []

    for query in queries:
        try:
            hits = hybrid_retrieve(query, COLLECTION_PAPERS)
            for hit in hits:
                # 用来源 + 文本前 40 字去重
                key = hit.get("metadata", {}).get("source", "") + hit["text"][:40]
                if key not in seen:
                    seen.add(key)
                    all_hits.append(hit)
        except Exception:
            continue

    # 按 rrf_score 降序重排
    all_hits.sort(key=lambda h: h.get("rrf_score", 0), reverse=True)
    return all_hits


def _build_rag_context(hits: list[dict], max_hits: int = 6) -> str:
    """格式化 RAG 结果为 Prompt 上下文，只取 top max_hits 条"""
    if not hits:
        return "（未检索到相关论文方法）"

    parts = []
    for i, hit in enumerate(hits[:max_hits], 1):
        meta   = hit.get("metadata", {})
        source = meta.get("source", "未知")
        score  = hit.get("rrf_score", hit.get("score", 0))
        text   = hit["text"][:250]
        parts.append(f"[{i}] 来源：{source}（RRF分 {score:.4f}）\n{text}")

    return "\n\n".join(parts)


def _extract_rag_sources(hits: list[dict]) -> list[str]:
    """提取 RAG 命中的唯一来源列表"""
    seen, result = set(), []
    for hit in hits:
        src = hit.get("metadata", {}).get("source", "")
        if src and src not in seen:
            seen.add(src)
            result.append(src)
    return result


# ── JSON 解析 ─────────────────────────────────────────────────────────────────

def _parse_json_output(raw: str) -> dict:
    """解析 LLM JSON 输出，处理 markdown 代码块等常见格式问题"""
    cleaned = re.sub(r"```(?:json)?\s*", "", raw)
    cleaned = re.sub(r"```\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass

    return {
        "recommended_models":  [],
        "assumptions":         [],
        "solution_framework":  raw[:200],
        "_parse_error":        True,
    }


def _validate_and_fill(parsed: dict, rag_sources: list[str]) -> dict:
    """
    校验输出结构，填充缺失字段。
    对 reference_source 做合法性检查：只保留出现在 RAG 实际命中来源里的引用。
    """
    models = parsed.get("recommended_models", [])

    # 过滤幻构的 reference_source（只允许真实 RAG 来源）
    valid_sources = set(rag_sources)
    for m in models:
        ref = m.get("reference_source", "")
        if ref and ref not in valid_sources:
            m["reference_source"] = f"{ref}（未命中，仅供参考）"

    result = {
        "recommended_models": models,
        "assumptions":        parsed.get("assumptions", []),
        "solution_framework": parsed.get("solution_framework", ""),
        "rag_sources":        rag_sources,  # 记录实际 RAG 来源，供 Orchestrator 使用
    }
    if parsed.get("_parse_error"):
        result["_parse_error"] = True
    return result


# ── LCEL Chain ────────────────────────────────────────────────────────────────

def _build_modeler_chain():
    llm    = _get_llm()
    prompt = ChatPromptTemplate.from_messages([
        ("system", MODELER_SYSTEM),
        ("human",  MODELER_HUMAN),
    ])
    return prompt | llm | StrOutputParser()


# ── 主入口 ────────────────────────────────────────────────────────────────────

def run_modeler(
    analyst_result: dict,
    verbose: bool = True,
    feedback_note: str = "",
    on_event=None,
    llm_config: dict | None = None,
) -> dict:
    """
    运行 Modeler Agent。

    参数：
        analyst_result: run_analyst() 的完整返回值
        verbose:        是否打印中间步骤日志
        feedback_note:  人工干预补充指导（可选）
        on_event:       实时日志回调函数 Callable[[str], None]（可选）

    返回：
        {{
            "agent":  "Modeler",
            "stage":  "model_selection",
            "output": {{
                "recommended_models": [
                    {{
                        "name":             str,
                        "applicable_to":    str,
                        "reason":           str,
                        "limitation":       str,
                        "reference_source": str,
                    }}
                ],
                "assumptions":       list[str],
                "solution_framework": str,
                "rag_sources":       list[str],
            }},
            "tokens_used": int,
            "elapsed_ms":  int,
        }}
    """
    start = time.time()
    def _log(msg: str):
        line = f"[Modeler] {msg}"
        if verbose:
            print(line)
        if on_event:
            on_event(line)

    analyst_output = analyst_result.get("output", {})

    with use_runtime_llm_config(llm_config), track_usage() as usage:
        def _cancelled_return(sources: list[str] | None = None):
            _log("收到中止信号，终止建模推荐")
            return {
                "agent":       "Modeler",
                "stage":       "model_selection",
                "output":      _validate_and_fill({}, sources or []),
                "cancelled":   True,
                "tokens_used": usage.to_dict()["total_tokens"],
                "usage":       usage.to_dict(),
                "elapsed_ms":  int((time.time() - start) * 1000),
            }

        if is_cancelled():
            return _cancelled_return()

        # ── Step 1：构建检索查询 ───────────────────────────────────────
        _log("Step 1：构建 Hybrid Search 查询...")
        queries = _build_search_queries(analyst_output)
        _log(f"  查询词（{len(queries)} 个）：{queries[:3]}")

        if is_cancelled():
            return _cancelled_return()

        # ── Step 2：Hybrid Search RAG ─────────────────────────────────
        _log("Step 2：Hybrid Search RAG 检索（论文库）...")
        try:
            rag_hits    = _run_hybrid_search(queries)
            rag_sources = _extract_rag_sources(rag_hits)
            _log(f"  命中 {len(rag_hits)} 个片段，来源：{rag_sources[:5]}")
        except Exception as e:
            _log(f"  RAG 检索失败（{e}），降级为无 RAG 模式")
            rag_hits    = []
            rag_sources = []

        if is_cancelled():
            return _cancelled_return(rag_sources)

        rag_context = _build_rag_context(rag_hits)

        # ── Step 3：LLM 建模推荐 ──────────────────────────────────────
        _log("Step 3：LLM 建模推荐中...")
        chain = _build_modeler_chain()

        feedback_block = (
            f"\n【人工补充指导（请优先采纳）】\n{feedback_note}\n"
            if feedback_note else ""
        )

        try:
            raw = chain.invoke({
                "background":     analyst_output.get("background", ""),
                "constraints":    "\n".join(
                    f"- {c}" for c in analyst_output.get("constraints", [])
                ),
                "objectives":     "\n".join(
                    f"{i+1}. {o}"
                    for i, o in enumerate(analyst_output.get("objectives", []))
                ),
                "feedback_block": feedback_block,
                "rag_context":    rag_context,
            })
            parsed = _parse_json_output(raw)
            output = _validate_and_fill(parsed, rag_sources)
        except Exception as e:
            _log(f"  LLM 调用失败：{e}")
            output = _validate_and_fill({}, rag_sources)
            output["_llm_error"] = str(e)

    elapsed_ms    = int((time.time() - start) * 1000)
    tokens_approx = len(rag_context) // 3
    usage_dict    = usage.to_dict()
    tokens_used   = usage_dict["total_tokens"] or tokens_approx
    _log(f"  完成，耗时 {elapsed_ms}ms，推荐模型 {len(output['recommended_models'])} 个")

    return {
        "agent":       "Modeler",
        "stage":       "model_selection",
        "output":      output,
        "tokens_used": tokens_used,
        "usage":       usage_dict,
        "elapsed_ms":  elapsed_ms,
    }
