"""
agents/analyst.py — Analyst Agent

职责：
  1. 接收赛题文本
  2. 拆解各小问目标列表
  3. Multi-Query RAG 检索相似历史赛题
  4. 调用 LLM 输出结构化问题分析
  5. 返回标准化 JSON

使用 LCEL Chain（非 AgentExecutor），流程完全确定。
"""

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

import config
from rag.retriever import multi_query_retrieve, COLLECTION_PROBLEMS
from utils.llm_factory import create_chat_model, is_cancelled, track_usage, use_runtime_llm_config

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ── Prompt ───────────────────────────────────────────────────────────────────

# 第一步：从赛题中快速拆解小问目标（轻量调用，为 RAG 检索做准备）
DECOMPOSE_SYSTEM = """你是一位数学建模专家。请从赛题文本中提取各小问的核心求解目标。
输出要求：
- 仅输出 JSON，格式为 {{"objectives": ["目标1", "目标2", ...]}}
- 每个目标用一句话概括，不超过 30 字
- 不要输出任何其他内容"""

DECOMPOSE_HUMAN = """赛题文本：
{problem_text}"""

# 第二步：结合 RAG 结果做完整分析
ANALYST_SYSTEM = """你是一位经验丰富的全国大学生数学建模竞赛（CUMCM）指导老师。
请对给定的赛题进行深度分析，结合参考历史赛题（若有）给出结构化分析结果。

输出要求：
- 仅输出 JSON，不要输出任何其他内容，不要使用 markdown 代码块
- 严格按照以下格式输出：
{{
  "background": "题目背景与所属领域（2-4句话）",
  "constraints": ["约束条件1", "约束条件2", ...],
  "objectives": ["小问1的求解目标", "小问2的求解目标", ...],
  "key_variables": ["关键变量1", "关键变量2", ...],
  "retrieved_cases": ["2021-A", "2019-B"],
  "case_insights": "参考历史赛题的解题思路对本题的启发（若无参考赛题则填空字符串）"
}}"""

ANALYST_HUMAN = """赛题文本：
{problem_text}

参考历史赛题（RAG 检索结果，相似度由高到低）：
{rag_context}

请输出结构化分析 JSON："""


# ── LLM 初始化 ────────────────────────────────────────────────────────────────

def _get_llm(temperature: float = 0.3, llm_config: dict | None = None):
    """按运行时配置初始化 Analyst LLM"""
    return create_chat_model("analyst", runtime_cfg=llm_config, temperature=temperature)


# ── RAG 上下文构建 ────────────────────────────────────────────────────────────

def _build_rag_context(hits: list[dict]) -> str:
    """将 RAG 检索结果格式化为 Prompt 中的参考上下文"""
    if not hits:
        return "（未检索到相关历史赛题）"

    parts = []
    for i, hit in enumerate(hits, 1):
        meta = hit.get("metadata", {})
        source = meta.get("source", "未知")
        score  = hit.get("score", 0)
        text   = hit["text"][:300]  # 截断避免上下文过长
        parts.append(f"[{i}] 来源：{source}（相似度 {score:.3f}）\n{text}")

    return "\n\n".join(parts)


def _extract_retrieved_sources(hits: list[dict]) -> list[str]:
    """从 RAG hits 中提取去重的来源列表"""
    seen   = set()
    result = []
    for hit in hits:
        src = hit.get("metadata", {}).get("source", "")
        if src and src not in seen:
            seen.add(src)
            result.append(src)
    return result


# ── JSON 解析与清洗 ───────────────────────────────────────────────────────────

def _parse_json_output(raw: str) -> dict:
    """
    解析 LLM 输出的 JSON，处理常见的格式问题：
    - 去除 markdown 代码块（```json ... ```）
    - 去除首尾多余空白
    - 解析失败时返回降级结构
    """
    # 去除 markdown 代码块
    cleaned = re.sub(r"```(?:json)?\s*", "", raw)
    cleaned = re.sub(r"```\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # 尝试提取第一个 { } 块
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass

    # 完全解析失败，返回降级结构（不抛异常，让流程继续）
    return {
        "background":      raw[:200],  # 把原始输出放进去方便调试
        "constraints":     [],
        "objectives":      [],
        "key_variables":   [],
        "retrieved_cases": [],
        "case_insights":   "",
        "_parse_error":    True,       # 标记解析失败，方便上层感知
    }


def _validate_and_fill(parsed: dict, rag_sources: list[str], sub_questions: list[str] | None = None) -> dict:
    """
    校验必要字段是否存在，缺失时填默认值。
    同时用 RAG 实际命中的来源覆盖 retrieved_cases
    （防止 LLM 幻构来源）。
    sub_questions: Step 1 拆解出的小问目标列表，直接写入 output。
    """
    result = {
        "background":      parsed.get("background", ""),
        "constraints":     parsed.get("constraints", []),
        "objectives":      parsed.get("objectives", []),
        "key_variables":   parsed.get("key_variables", []),
        "retrieved_cases": rag_sources,   # 强制用真实 RAG 来源，不用 LLM 生成的
        "case_insights":   parsed.get("case_insights", ""),
        "sub_questions":   sub_questions or [],  # Step 1 拆解出的小问列表
    }
    if parsed.get("_parse_error"):
        result["_parse_error"] = True
    return result


# ── LCEL Chain 构建 ───────────────────────────────────────────────────────────

def _build_decompose_chain() -> object:
    """构建小问拆解 Chain（轻量，仅用于生成 RAG 查询）"""
    llm    = _get_llm(temperature=0.1)
    prompt = ChatPromptTemplate.from_messages([
        ("system", DECOMPOSE_SYSTEM),
        ("human",  DECOMPOSE_HUMAN),
    ])
    return prompt | llm | StrOutputParser()


def _build_analyst_chain() -> object:
    """构建主分析 Chain"""
    llm    = _get_llm(temperature=0.3)
    prompt = ChatPromptTemplate.from_messages([
        ("system", ANALYST_SYSTEM),
        ("human",  ANALYST_HUMAN),
    ])
    return prompt | llm | StrOutputParser()


# ── 主入口 ────────────────────────────────────────────────────────────────────

def run_analyst(
    problem_text: str,
    verbose: bool = True,
    data_context: str = "",
    feedback_note: str = "",
    on_event=None,
    llm_config: dict | None = None,
) -> dict:
    """
    运行 Analyst Agent，返回标准化输出 JSON。

    参数：
        problem_text:  赛题文本（PDF 预处理后的纯文本）
        verbose:       是否打印中间步骤日志
        data_context:  可选的附件数据探查摘要（EDA）
        feedback_note: 人工干预补充指导（可选）
        on_event:      实时日志回调函数 Callable[[str], None]（可选）

    返回：
        {
            "agent":   "Analyst",
            "stage":   "problem_analysis",
            "output":  {
                "background":      str,
                "constraints":     list[str],
                "objectives":      list[str],
                "key_variables":   list[str],
                "retrieved_cases": list[str],
                "case_insights":   str,
            },
            "tokens_used": int,   # 近似值（两次调用之和）
            "elapsed_ms":  int,
        }
    """
    start = time.time()
    def _log(msg: str):
        line = f"[Analyst] {msg}"
        if verbose:
            print(line)
        if on_event:
            on_event(line)

    with use_runtime_llm_config(llm_config), track_usage() as usage:
        def _cancelled_return(partial_out: dict | None = None):
            elapsed = int((time.time() - start) * 1000)
            _log("收到中止信号，终止题目分析")
            return {
                "agent":       "Analyst",
                "stage":       "problem_analysis",
                "output":      partial_out or _validate_and_fill({}, []),
                "cancelled":   True,
                "tokens_used": usage.to_dict()["total_tokens"],
                "usage":       usage.to_dict(),
                "elapsed_ms":  elapsed,
            }

        if is_cancelled():
            return _cancelled_return()

        # ── Step 1：快速拆解小问，获取 RAG 查询列表 ──────────────────────
        _log("Step 1：拆解小问目标...")
        decompose_chain = _build_decompose_chain()

        enriched_problem = problem_text
        if data_context:
            enriched_problem += f"\n\n【附件数据结构摘要】\n{data_context}"
        if feedback_note:
            enriched_problem += f"\n\n【人工补充指导】\n{feedback_note}"

        fatal_llm_error = ""
        try:
            decompose_raw = decompose_chain.invoke({"problem_text": problem_text[:2000]})
            decompose_parsed = _parse_json_output(decompose_raw)
            objectives_for_rag = decompose_parsed.get("objectives", [])
        except Exception as e:
            err_s = str(e)
            _log(f"  小问拆解失败（{err_s}），使用全文作为单一查询")
            objectives_for_rag = [problem_text[:200]]
            if any(tok in err_s for tok in ("401", "403", "Unsupported model", "Authentication", "invalid_request_error", "API Key")):
                fatal_llm_error = err_s

        if is_cancelled():
            return _cancelled_return(_validate_and_fill({}, [], sub_questions=objectives_for_rag))

        _log(f"  拆解出 {len(objectives_for_rag)} 个小问目标")

        if fatal_llm_error:
            _log(f"  ❌ LLM 配置/认证异常，跳过后续检索与调用：{fatal_llm_error}")
            output = _validate_and_fill({}, [], sub_questions=objectives_for_rag)
            output["_llm_error"] = fatal_llm_error
            elapsed_ms = int((time.time() - start) * 1000)
            usage_dict = usage.to_dict()
            return {
                "agent":       "Analyst",
                "stage":       "problem_analysis",
                "output":      output,
                "tokens_used": usage_dict["total_tokens"],
                "usage":       usage_dict,
                "elapsed_ms":  elapsed_ms,
            }

        # ── Step 2：Multi-Query RAG 检索 ─────────────────────────────────
        _log("Step 2：Multi-Query RAG 检索...")
        try:
            rag_hits = multi_query_retrieve(objectives_for_rag, COLLECTION_PROBLEMS)
            rag_sources = _extract_retrieved_sources(rag_hits)
            _log(f"  命中 {len(rag_hits)} 个片段，来源：{rag_sources}")
        except Exception as e:
            _log(f"  RAG 检索失败（{e}），降级为无 RAG 模式")
            rag_hits    = []
            rag_sources = []

        if is_cancelled():
            return _cancelled_return(_validate_and_fill({}, rag_sources, sub_questions=objectives_for_rag))

        rag_context = _build_rag_context(rag_hits)

        # ── Step 3：主分析 Chain ──────────────────────────────────────────
        _log("Step 3：LLM 分析中...")
        analyst_chain = _build_analyst_chain()

        try:
            analyst_raw = analyst_chain.invoke({
                "problem_text": enriched_problem,
                "rag_context":  rag_context,
            })
            parsed  = _parse_json_output(analyst_raw)
            output  = _validate_and_fill(parsed, rag_sources, sub_questions=objectives_for_rag)
        except Exception as e:
            _log(f"  LLM 调用失败：{e}")
            output = _validate_and_fill({}, rag_sources, sub_questions=objectives_for_rag)
            output["_llm_error"] = str(e)

    elapsed_ms = int((time.time() - start) * 1000)
    _log(f"  完成，耗时 {elapsed_ms}ms")

    tokens_approx = len(problem_text + rag_context) // 3
    usage_dict = usage.to_dict()
    tokens_used = usage_dict["total_tokens"] or tokens_approx

    return {
        "agent":       "Analyst",
        "stage":       "problem_analysis",
        "output":      output,
        "tokens_used": tokens_used,
        "usage":       usage_dict,
        "elapsed_ms":  elapsed_ms,
    }