"""
agents/writer.py — Writer Agent

职责：
  1. 接收 Orchestrator 压缩后的 writer_context
  2. 根据 WRITER_MODEL 是否支持多模态自动切换模式
  3. 生成三个论文核心片段：摘要、建模假设、结果分析
  4. 摘要必须引用 abstract_anchors 中的模型名称和核心数值

两种模式：
  多模态模式：image_base64 + numerical_analysis + abstract_anchors → claude/gpt-4o
  降级模式：  plot_description + numerical_analysis + abstract_anchors → 纯文本模型
"""

import base64
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

import config

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic


# ── Prompt ───────────────────────────────────────────────────────────────────

# 摘要生成 Prompt（两种模式共用，内容通过变量区分）
ABSTRACT_SYSTEM = """你是一位全国大学生数学建模竞赛（CUMCM）论文写作专家。
请根据提供的建模信息，生成一段高质量的论文摘要。

摘要写作要求：
1. 字数 300～500 字
2. 必须包含以下锚点信息，不得遗漏或模糊化：
   - 使用的模型名称：{model_names}
   - 核心数值结果：{key_numbers}
   - 约束是否满足：{constraints_met}
3. 结构：问题描述（1-2句）→ 方法概述（2-3句）→ 主要结论（2-3句，必须含具体数值）
4. 语言简洁专业，避免口语化表达
5. 不要出现"本文"以外的第一人称"""

ABSTRACT_HUMAN_TEXT = """题目背景：{background}
求解目标：{objectives}
建模假设（节选）：{assumptions}
数值结果：{numerical_analysis}
图表描述：{plot_description}

请生成论文摘要："""

ABSTRACT_HUMAN_VISION = """题目背景：{background}
求解目标：{objectives}
建模假设（节选）：{assumptions}
数值分析：{numerical_analysis}

请结合以上信息和图表内容，生成论文摘要："""

# 建模假设 Prompt
ASSUMPTION_SYSTEM = """你是一位数学建模论文写作专家。
请将原始假设列表润色为符合竞赛论文规范的建模假设章节。

要求：
1. 保持原始假设的完整性，不得遗漏
2. 每条假设单独一行，用序号标注
3. 语言表达简洁、严谨，有必要时补充假设的合理性说明
4. 不超过 15 条假设"""

ASSUMPTION_HUMAN = """原始假设列表：
{assumptions}

题目背景（供参考）：{background}

请输出规范化的建模假设："""

# 结果分析 Prompt
RESULT_SYSTEM = """你是一位数学建模论文写作专家，擅长数据分析与结论阐述。
请根据计算结果生成论文的结果分析章节。

写作要求：
1. 字数 500～800 字
2. 必须引用具体数值，不能只有定性描述
3. 结构：各小问结果逐一分析 → 结果间的逻辑关联 → 结论合理性验证
4. 如有图表，需在文中引用并解读图表所揭示的规律
5. 指出模型的适用边界和可能的改进方向"""

RESULT_HUMAN_TEXT = """各小问数值结果：
{numerical_results_text}

数值逻辑关联分析：
{numerical_analysis}

图表描述：
{plot_description}

请生成结果分析章节："""

RESULT_HUMAN_VISION = """各小问数值结果：
{numerical_results_text}

数值逻辑关联分析：
{numerical_analysis}

请结合以上信息和图表内容，生成结果分析章节："""


# ── LLM 初始化 ────────────────────────────────────────────────────────────────

def _get_writer_llm():
    """
    根据 WRITER_MODEL 初始化对应的 LLM 客户端。
    支持 Anthropic Claude 和 OpenAI 兼容接口。
    """
    model = config.WRITER_MODEL

    if model.startswith("claude"):
        return ChatAnthropic(
            model=model,
            api_key=config.ANTHROPIC_API_KEY,
            temperature=0.5,   # 写作任务适度提高温度，增加表达多样性
            max_tokens=2000,
        )
    else:
        # OpenAI / DeepSeek 兼容接口
        base_url = (
            config.DEEPSEEK_BASE_URL
            if "deepseek" in model.lower()
            else None
        )
        api_key = (
            config.DEEPSEEK_API_KEY
            if "deepseek" in model.lower()
            else config.OPENAI_API_KEY
        )
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.5,
            max_tokens=2000,
        )


# ── 上下文处理 ────────────────────────────────────────────────────────────────

def _format_numerical_results(numerical_results: dict) -> str:
    """将 numerical_results 字典格式化为可读文本"""
    if not numerical_results:
        return "（无数值结果）"

    lines = []
    for key, val in numerical_results.items():
        obj    = val.get("objective", "")
        stdout = val.get("stdout", "")
        result = val.get("result", {})

        line = f"【{obj[:50]}】\n"
        if stdout:
            line += f"  计算输出：{stdout[:200]}\n"
        if result:
            line += f"  结论：{json.dumps(result, ensure_ascii=False)[:150]}\n"
        lines.append(line)

    return "\n".join(lines)


def _build_image_message(image_b64: str, text_content: str) -> list:
    """
    构建包含图片的多模态消息内容。
    text_content 是文字部分的 Prompt。
    """
    return [
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{image_b64}",
            },
        },
        {
            "type": "text",
            "text": text_content,
        },
    ]


# ── 三个片段生成函数 ──────────────────────────────────────────────────────────

def _generate_abstract(
    writer_context: dict,
    llm,
    is_multimodal: bool,
    verbose: bool,
) -> str:
    """生成摘要（300-500字），必须引用 abstract_anchors"""
    _log = lambda msg: print(f"[Writer]   {msg}") if verbose else None
    _log("生成摘要...")

    anchors    = writer_context.get("abstract_anchors", {})
    image_b64  = writer_context.get("image_base64", "")

    # 格式化 abstract_anchors
    model_names     = "、".join(anchors.get("model_names", []))
    key_numbers_raw = anchors.get("key_numbers", {})
    key_numbers     = json.dumps(key_numbers_raw, ensure_ascii=False) \
                      if key_numbers_raw else "见数值结果"
    constraints_met = "是" if anchors.get("constraints_met") else "需进一步验证"

    system_filled = ABSTRACT_SYSTEM.format(
        model_names     = model_names or "各推荐模型",
        key_numbers     = key_numbers,
        constraints_met = constraints_met,
    )

    try:
        if is_multimodal and image_b64:
            _log("  使用多模态模式（图片 + 文字）")
            text_part = ABSTRACT_HUMAN_VISION.format(
                background        = writer_context.get("background", ""),
                objectives        = "\n".join(
                    f"{i+1}. {o}" for i, o in
                    enumerate(writer_context.get("objectives", []))
                ),
                assumptions       = "\n".join(
                    f"- {a}" for a in writer_context.get("assumptions", [])[:5]
                ),
                numerical_analysis = writer_context.get("numerical_analysis", ""),
            )
            human_content = _build_image_message(image_b64, text_part)
            from langchain_core.messages import HumanMessage, SystemMessage
            messages = [
                SystemMessage(content=system_filled),
                HumanMessage(content=human_content),
            ]
            response = llm.invoke(messages)
            return response.content.strip()

        else:
            _log("  使用文本模式（数值描述 + 图表文字）")

            from langchain_core.messages import HumanMessage, SystemMessage

            human_text = ABSTRACT_HUMAN_TEXT.format(
                background=writer_context.get("background", ""),
                objectives="\n".join(
                    f"{i + 1}. {o}" for i, o in
                    enumerate(writer_context.get("objectives", []))
                ),
                assumptions="\n".join(
                    f"- {a}" for a in writer_context.get("assumptions", [])[:5]
                ),
                numerical_analysis=writer_context.get("numerical_analysis", ""),
                plot_description=writer_context.get("plot_description", ""),
            )

            messages = [
                SystemMessage(content=system_filled),
                HumanMessage(content=human_text),
            ]

            response = llm.invoke(messages)
            return response.content.strip()

    except Exception as e:
        _log(f"  摘要生成失败：{e}")
        return f"（摘要生成失败：{e}）"


def _generate_assumptions(
    writer_context: dict,
    llm,
    verbose: bool,
) -> str:
    """润色建模假设列表"""
    _log = lambda msg: print(f"[Writer]   {msg}") if verbose else None
    _log("润色建模假设...")

    assumptions = writer_context.get("assumptions", [])
    if not assumptions:
        return "（无建模假设）"

    prompt = ChatPromptTemplate.from_messages([
        ("system", ASSUMPTION_SYSTEM),
        ("human",  ASSUMPTION_HUMAN),
    ])
    chain = prompt | llm | StrOutputParser()

    try:
        return chain.invoke({
            "assumptions": "\n".join(f"- {a}" for a in assumptions),
            "background":  writer_context.get("background", ""),
        })
    except Exception as e:
        _log(f"  假设润色失败：{e}")
        # 降级：直接返回原始假设列表
        return "\n".join(f"{i+1}. {a}" for i, a in enumerate(assumptions))


def _generate_result_analysis(
    writer_context: dict,
    llm,
    is_multimodal: bool,
    verbose: bool,
) -> str:
    """生成结果分析（500-800字）"""
    _log = lambda msg: print(f"[Writer]   {msg}") if verbose else None
    _log("生成结果分析...")

    image_b64           = writer_context.get("image_base64", "")
    numerical_results   = writer_context.get("num_results", {})
    numerical_analysis  = writer_context.get("numerical_analysis", "")
    plot_description    = writer_context.get("plot_description", "")

    numerical_results_text = _format_numerical_results(numerical_results)

    try:
        if is_multimodal and image_b64:
            _log("  使用多模态模式")
            text_part = RESULT_HUMAN_VISION.format(
                numerical_results_text = numerical_results_text,
                numerical_analysis     = numerical_analysis,
            )
            human_content = _build_image_message(image_b64, text_part)
            from langchain_core.messages import HumanMessage, SystemMessage
            messages = [
                SystemMessage(content=RESULT_SYSTEM),
                HumanMessage(content=human_content),
            ]
            response = llm.invoke(messages)
            return response.content.strip()

        else:
            _log("  使用文本模式")
            prompt = ChatPromptTemplate.from_messages([
                ("system", RESULT_SYSTEM),
                ("human",  RESULT_HUMAN_TEXT),
            ])
            chain = prompt | llm | StrOutputParser()
            return chain.invoke({
                "numerical_results_text": numerical_results_text,
                "numerical_analysis":     numerical_analysis,
                "plot_description":       plot_description,
            })

    except Exception as e:
        _log(f"  结果分析生成失败：{e}")
        return f"（结果分析生成失败：{e}）"


# ── 主入口 ────────────────────────────────────────────────────────────────────

def run_writer(writer_context: dict, verbose: bool = True) -> dict:
    """
    运行 Writer Agent。

    参数：
        writer_context: Orchestrator 的 build_writer_context() 输出
        verbose:        是否打印中间步骤日志

    返回：
        {
            "agent": "Writer",
            "stage": "paper_generation",
            "output": {
                "abstract":            str,  # 摘要（300-500字）
                "assumptions_section": str,  # 建模假设章节
                "result_analysis":     str,  # 结果分析（500-800字）
                "mode":                str,  # "multimodal" 或 "text"
            },
            "tokens_used": int,
            "elapsed_ms":  int,
        }
    """
    start = time.time()
    _log  = lambda msg: print(f"[Writer] {msg}") if verbose else None

    # ── 判断模式 ──────────────────────────────────────────────────
    is_multimodal = (
        config.writer_is_multimodal()
        and bool(writer_context.get("image_base64"))
    )
    mode = "multimodal" if is_multimodal else "text"
    _log(f"模式：{mode}（WRITER_MODEL={config.WRITER_MODEL}）")

    # ── 初始化 LLM ────────────────────────────────────────────────
    try:
        llm = _get_writer_llm()
    except Exception as e:
        _log(f"LLM 初始化失败：{e}")
        return {
            "agent": "Writer",
            "stage": "paper_generation",
            "output": {
                "abstract":            f"（Writer LLM 初始化失败：{e}）",
                "assumptions_section": "",
                "result_analysis":     "",
                "mode":                mode,
                "_error":              str(e),
            },
            "tokens_used": 0,
            "elapsed_ms":  int((time.time() - start) * 1000),
        }

    # ── 依次生成三个片段 ──────────────────────────────────────────
    abstract            = _generate_abstract(writer_context, llm, is_multimodal, verbose)
    assumptions_section = _generate_assumptions(writer_context, llm, verbose)
    result_analysis     = _generate_result_analysis(writer_context, llm, is_multimodal, verbose)

    elapsed_ms = int((time.time() - start) * 1000)
    _log(f"完成，耗时 {elapsed_ms}ms")

    return {
        "agent": "Writer",
        "stage": "paper_generation",
        "output": {
            "abstract":            abstract,
            "assumptions_section": assumptions_section,
            "result_analysis":     result_analysis,
            "mode":                mode,
        },
        "tokens_used": (len(abstract) + len(assumptions_section) + len(result_analysis)) // 3,
        "elapsed_ms":  elapsed_ms,
    }


# ── build_writer_context（放在 writer.py 里，orchestrator 直接调用）────────────

def build_writer_context(
    analyst_result: dict,
    modeler_result: dict,
    coder_result:   dict,
) -> dict:
    """
    从三个 Agent 的输出中提取关键字段，构建压缩后的 Writer 上下文。
    同时生成 abstract_anchors，强制 Writer 在摘要中引用关键数值。

    放在 writer.py 而非 orchestrator.py，原因：
    上下文结构与 Writer 的 Prompt 设计强相关，放在一起便于维护。
    """
    analyst_out = analyst_result.get("output", {})
    modeler_out = modeler_result.get("output", {})
    coder_out   = coder_result.get("output",   {})

    # ── 提取各 Agent 关键字段 ─────────────────────────────────────
    background   = analyst_out.get("background", "")
    objectives   = analyst_out.get("objectives", [])
    constraints  = analyst_out.get("constraints", [])

    models       = modeler_out.get("recommended_models", [])
    assumptions  = modeler_out.get("assumptions", [])

    num_results  = coder_out.get("numerical_results", {})
    num_analysis = coder_out.get("numerical_analysis", "")
    plot_desc    = coder_out.get("plot_description", "")
    image_b64    = coder_out.get("image_base64", "")
    needs_review = coder_out.get("needs_review", False)

    # ── 构建 abstract_anchors（摘要锚点）─────────────────────────
    # 从 numerical_results 中提取核心数值
    key_numbers = {}
    for q_key, q_val in num_results.items():
        result_dict = q_val.get("result", {})
        if isinstance(result_dict, dict):
            key_numbers.update(result_dict)
        stdout = q_val.get("stdout", "")
        # 从 stdout 中提取数字（简单正则，提取带单位的数值）
        for m in re.findall(r'[\u4e00-\u9fff\w]+[：:]\s*([\d.]+\s*[\u4e00-\u9fff\w%]*)', stdout):
            if len(key_numbers) < 8:   # 最多保留 8 个数值
                key_numbers[f"指标{len(key_numbers)+1}"] = m

    abstract_anchors = {
        "model_names":      [m["name"] for m in models],
        "key_numbers":      key_numbers,
        "constraints_met":  not needs_review,
    }

    return {
        # 来自 Analyst
        "background":   background,
        "objectives":   objectives,
        "constraints":  constraints,
        # 来自 Modeler
        "models":       models,
        "assumptions":  assumptions,
        # 来自 Coder
        "num_results":          num_results,
        "numerical_analysis":   num_analysis,
        "plot_description":     plot_desc,
        "image_base64":         image_b64,
        "needs_review":         needs_review,
        # 摘要锚点
        "abstract_anchors":     abstract_anchors,
    }
