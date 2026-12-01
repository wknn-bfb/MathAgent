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
from utils.llm_factory import (
    create_chat_model,
    is_cancelled,
    is_writer_multimodal,
    resolve_agent_config,
    track_usage,
    use_runtime_llm_config,
)

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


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

# 问题重述与分析 Prompt
PROBLEM_RESTATEMENT_SYSTEM = """你是一位全国大学生数学建模竞赛（CUMCM）论文写作专家。
请根据赛题背景、求解目标和约束条件，撰写规范的"一、问题重述与分析"章节（300～500字），包括背景梳理、各小问求解任务分解及核心难点分析。"""

PROBLEM_RESTATEMENT_HUMAN = """题目背景：{background}
求解目标：
{objectives}
约束条件：
{constraints}
{feedback_block}
请输出问题重述与分析章节："""

# 符号说明表 Prompt
NOTATIONS_SYSTEM = """你是一位数学建模论文写作专家。
请根据关键变量和建模方法，输出一份规范的 Markdown 符号说明表。
要求：
1. 严格使用三列表格格式：| 符号 | 含义 | 说明/单位 |
2. 符号优先使用标准数学字母（如 x_i, t, C, \\eta 等）
3. 条目数控制在 5～15 个之间，仅输出 Markdown 表格，不要多余解释"""

NOTATIONS_HUMAN = """关键变量：{key_variables}
推荐模型：{model_names}
求解目标：{objectives}

请输出符号说明 Markdown 表格："""

# 模型建立与求解 Prompt
MODEL_FORMULATION_SYSTEM = """你是一位全国大学生数学建模竞赛（CUMCM）论文写作专家。
请根据建模方案与实际计算结果，撰写论文的"三、模型建立与求解"核心章节（500～900字）。
要求：
1. 按小问逐一阐述所采用的数学模型、目标函数与约束条件（使用标准 LaTeX 公式 `$...$` 或 `$$...$$`）
2. 结合实际算法实现与校验结果，说明求解流程与数值结论
3. 语言严谨学术，逻辑连贯"""

MODEL_FORMULATION_HUMAN = """题目背景：{background}
整体求解思路：{solution_framework}
推荐模型列表：
{models_text}
各小问实现与数值结果：
{numerical_results_text}
{feedback_block}
请输出模型建立与求解章节："""


# ── LLM 初始化 ────────────────────────────────────────────────────────────────

def _get_writer_llm(llm_config: dict | None = None):
    """根据运行时配置初始化 Writer LLM（支持 Anthropic 与 OpenAI 兼容接口）"""
    return create_chat_model(
        "writer",
        runtime_cfg=llm_config,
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


def _build_image_message(images_b64: str | list[str], text_content: str) -> list:
    """
    构建包含单张或多张图片的多模态消息内容（最多 6 张图）。
    text_content 是文字部分的 Prompt。
    """
    if isinstance(images_b64, str):
        imgs = [images_b64] if images_b64 else []
    else:
        imgs = [b for b in (images_b64 or []) if b][:6]

    content = [
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/png;base64,{b64}",
            },
        }
        for b64 in imgs
    ]
    content.append({"type": "text", "text": text_content})
    return content


# ── 三个片段生成函数 ──────────────────────────────────────────────────────────

def _mcm_directive(writer_context: dict) -> str:
    if (writer_context.get("contest_mode") or "").lower() != "mcm":
        return ""
    return (
        "\n\n[LANGUAGE & STYLE OVERRIDE — MCM/ICM ENGLISH PAPER]\n"
        "Write the ENTIRE output strictly in formal, concise American English matching "
        "MCM/ICM Outstanding/Meritorious Winner paper style. Translate any Chinese variable "
        "descriptions or model names into natural mathematical English. Do NOT output Chinese prose. "
        "Use Markdown tables (e.g. `| Symbol | Definition | Unit |`) and LaTeX math (`$...$` / `$$...$$`)."
    )


def _generate_abstract(
    writer_context: dict,
    llm,
    is_multimodal: bool,
    verbose: bool,
    on_event=None,
) -> str:
    """生成摘要（300-500字），必须引用 abstract_anchors"""
    def _log(msg: str):
        line = f"[Writer]   {msg}"
        if verbose:
            print(line)
        if on_event:
            on_event(line)

    _log("生成摘要...")

    anchors = writer_context.get("abstract_anchors", {})
    plots = writer_context.get("plots") or (
        [writer_context["image_base64"]] if writer_context.get("image_base64") else []
    )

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
    ) + _mcm_directive(writer_context)

    try:
        if is_multimodal and plots:
            _log(f"  使用多模态模式（{len(plots)} 张图表 + 文字）")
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
            human_content = _build_image_message(plots, text_part)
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

            plot_desc_text = "\n".join(
                f"- 图{i+1}: {d}" for i, d in enumerate(writer_context.get("plot_descriptions") or [])
                if d
            ) or writer_context.get("plot_description", "")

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
                plot_description=plot_desc_text,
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
        ("system", ASSUMPTION_SYSTEM + _mcm_directive(writer_context)),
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
    on_event=None,
) -> str:
    """生成结果分析（500-800字）"""
    def _log(msg: str):
        line = f"[Writer]   {msg}"
        if verbose:
            print(line)
        if on_event:
            on_event(line)

    _log("生成结果分析...")

    plots               = writer_context.get("plots") or (
        [writer_context["image_base64"]] if writer_context.get("image_base64") else []
    )
    numerical_results   = writer_context.get("num_results", {})
    numerical_analysis  = writer_context.get("numerical_analysis", "")
    plot_description    = "\n".join(
        f"- 图{i+1}: {d}" for i, d in enumerate(writer_context.get("plot_descriptions") or [])
        if d
    ) or writer_context.get("plot_description", "")

    numerical_results_text = _format_numerical_results(numerical_results)

    try:
        if is_multimodal and plots:
            _log(f"  使用多模态模式（{len(plots)} 张图）")
            text_part = RESULT_HUMAN_VISION.format(
                numerical_results_text = numerical_results_text,
                numerical_analysis     = numerical_analysis,
            )
            human_content = _build_image_message(plots, text_part)
            from langchain_core.messages import HumanMessage, SystemMessage
            messages = [
                SystemMessage(content=RESULT_SYSTEM + _mcm_directive(writer_context)),
                HumanMessage(content=human_content),
            ]
            response = llm.invoke(messages)
            return response.content.strip()

        else:
            _log("  使用文本模式")
            prompt = ChatPromptTemplate.from_messages([
                ("system", RESULT_SYSTEM + _mcm_directive(writer_context)),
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


def _generate_problem_restatement(
    writer_context: dict,
    llm,
    feedback_note: str = "",
) -> str:
    """生成问题重述与分析章节"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", PROBLEM_RESTATEMENT_SYSTEM + _mcm_directive(writer_context)),
        ("human",  PROBLEM_RESTATEMENT_HUMAN),
    ])
    chain = prompt | llm | StrOutputParser()
    objectives = "\n".join(f"{i+1}. {o}" for i, o in enumerate(writer_context.get("objectives", [])))
    constraints = "\n".join(f"- {c}" for c in writer_context.get("constraints", []))
    fb = f"\n【人工指导】\n{feedback_note}\n" if feedback_note else ""
    try:
        return chain.invoke({
            "background":     writer_context.get("background", ""),
            "objectives":     objectives or "（未提供求解目标）",
            "constraints":    constraints or "（无显式约束）",
            "feedback_block": fb,
        }).strip()
    except Exception:
        return f"### 背景\n{writer_context.get('background', '')}\n\n### 求解任务\n{objectives}"


def _generate_notations_table(writer_context: dict, llm) -> str:
    """生成符号说明 Markdown 表格"""
    key_vars = writer_context.get("key_variables", [])
    models = writer_context.get("models", [])
    objectives = writer_context.get("objectives", [])
    prompt = ChatPromptTemplate.from_messages([
        ("system", NOTATIONS_SYSTEM + _mcm_directive(writer_context)),
        ("human",  NOTATIONS_HUMAN),
    ])
    chain = prompt | llm | StrOutputParser()
    try:
        return chain.invoke({
            "key_variables": "、".join(key_vars) or "决策变量、目标函数值",
            "model_names":   "、".join(m.get("name", "") for m in models) or "数学规划模型",
            "objectives":    "；".join(objectives[:5]),
        }).strip()
    except Exception:
        rows = ["| 符号 | 含义 | 说明/单位 |", "| --- | --- | --- |"]
        for i, v in enumerate(key_vars[:10], 1):
            rows.append(f"| $x_{i}$ | {v} | 问题核心变量 |")
        return "\n".join(rows)


def _generate_model_formulation(
    writer_context: dict,
    llm,
    feedback_note: str = "",
) -> str:
    """生成模型建立与求解章节"""
    models = writer_context.get("models", [])
    models_text = "\n".join(
        f"- {m.get('name', '')}（适用：{m.get('applicable_to', '')}）：{m.get('reason', '')}"
        for m in models
    ) or "（见建模方案）"
    num_text = _format_numerical_results(writer_context.get("num_results", {}))
    fb = f"\n【人工指导】\n{feedback_note}\n" if feedback_note else ""

    prompt = ChatPromptTemplate.from_messages([
        ("system", MODEL_FORMULATION_SYSTEM + _mcm_directive(writer_context)),
        ("human",  MODEL_FORMULATION_HUMAN),
    ])
    chain = prompt | llm | StrOutputParser()
    try:
        return chain.invoke({
            "background":             writer_context.get("background", ""),
            "solution_framework":     writer_context.get("solution_framework", ""),
            "models_text":            models_text,
            "numerical_results_text": num_text,
            "feedback_block":         fb,
        }).strip()
    except Exception:
        return f"整体思路：{writer_context.get('solution_framework', '')}\n\n{models_text}"


# ── 主入口 ────────────────────────────────────────────────────────────────────

def run_writer(
    writer_context: dict,
    verbose: bool = True,
    feedback_note: str = "",
    on_event=None,
    llm_config: dict | None = None,
) -> dict:
    """
    运行 Writer Agent。

    参数：
        writer_context: Orchestrator 的 build_writer_context() 输出
        verbose:        是否打印中间步骤日志
        feedback_note:  人工写作补充指导（可选）
        on_event:       实时日志回调 Callable[[str], None]（可选）

    返回：
        {
            "agent": "Writer",
            "stage": "paper_generation",
            "output": {
                "abstract":            str,  # 摘要（300-500字）
                "problem_restatement": str,  # 问题重述与分析
                "assumptions_section": str,  # 建模假设章节
                "notations_table":     str,  # 符号说明 Markdown 表
                "model_formulation":   str,  # 模型建立与求解章节
                "result_analysis":     str,  # 结果分析（500-800字）
                "mode":                str,  # "multimodal" 或 "text"
            },
            "tokens_used": int,
            "elapsed_ms":  int,
        }
    """
    start = time.time()
    def _log(msg: str):
        line = f"[Writer] {msg}"
        if verbose:
            print(line)
        if on_event:
            on_event(line)

    with use_runtime_llm_config(llm_config), track_usage() as usage:
        resolved_writer = resolve_agent_config("writer", llm_config)
        has_images = bool(writer_context.get("plots") or writer_context.get("image_base64"))
        is_multimodal = is_writer_multimodal(llm_config) and has_images
        mode = "multimodal" if is_multimodal else "text"
        _log(f"模式：{mode}（WRITER_MODEL={resolved_writer['model']}）")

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
                    "problem_restatement": "",
                    "assumptions_section": "",
                    "notations_table":     "",
                    "model_formulation":   "",
                    "result_analysis":     "",
                    "mode":                mode,
                    "_error":              str(e),
                },
                "tokens_used": 0,
                "usage":       usage.to_dict(),
                "elapsed_ms":  int((time.time() - start) * 1000),
            }

        eff_note = feedback_note or writer_context.get("feedback_note", "")

        # ── 依次生成完整论文核心章节（支持每章间安全中止）──────────────────
        abstract = problem_restatement = assumptions_section = notations_table = model_formulation = result_analysis = ""
        section_jobs = [
            ("abstract", lambda: _generate_abstract(writer_context, llm, is_multimodal, verbose, on_event=on_event)),
            ("problem_restatement", lambda: (_log("生成问题重述与分析..."), _generate_problem_restatement(writer_context, llm, feedback_note=eff_note))[1]),
            ("assumptions_section", lambda: _generate_assumptions(writer_context, llm, verbose)),
            ("notations_table", lambda: (_log("生成符号说明表..."), _generate_notations_table(writer_context, llm))[1]),
            ("model_formulation", lambda: (_log("生成模型建立与求解..."), _generate_model_formulation(writer_context, llm, feedback_note=eff_note))[1]),
            ("result_analysis", lambda: _generate_result_analysis(writer_context, llm, is_multimodal, verbose, on_event=on_event)),
        ]
        section_outputs: dict[str, str] = {}
        was_cancelled = False
        for sec_name, sec_fn in section_jobs:
            if is_cancelled():
                was_cancelled = True
                _log(f"收到中止信号，停止撰写后续章节（已止步于 {sec_name}）")
                break
            section_outputs[sec_name] = sec_fn()

        abstract            = section_outputs.get("abstract", "")
        problem_restatement = section_outputs.get("problem_restatement", "")
        assumptions_section = section_outputs.get("assumptions_section", "")
        notations_table     = section_outputs.get("notations_table", "")
        model_formulation   = section_outputs.get("model_formulation", "")
        result_analysis     = section_outputs.get("result_analysis", "")

    elapsed_ms = int((time.time() - start) * 1000)
    _log(f"完成，耗时 {elapsed_ms}ms")

    all_text_len = sum(
        len(s) for s in (
            abstract, problem_restatement, assumptions_section,
            notations_table, model_formulation, result_analysis,
        )
    )
    usage_dict = usage.to_dict()
    tokens_used = usage_dict["total_tokens"] or (all_text_len // 3)
    return {
        "agent": "Writer",
        "stage": "paper_generation",
        "output": {
            "abstract":            abstract,
            "problem_restatement": problem_restatement,
            "assumptions_section": assumptions_section,
            "notations_table":     notations_table,
            "model_formulation":   model_formulation,
            "result_analysis":     result_analysis,
            "mode":                mode,
        },
        "cancelled":   was_cancelled,
        "tokens_used": tokens_used,
        "usage":       usage_dict,
        "elapsed_ms":  elapsed_ms,
    }


# ── build_writer_context（放在 writer.py 里，orchestrator 直接调用）────────────

def build_writer_context(
    analyst_result: dict,
    modeler_result: dict,
    coder_result:   dict,
    feedback_note:  str = "",
    contest_mode:   str = "cumcm",
) -> dict:
    """
    从三个 Agent 的输出中提取关键字段，构建压缩后的 Writer 上下文。
    同时生成 abstract_anchors，强制 Writer 在摘要中引用关键数值。
    """
    analyst_out = analyst_result.get("output", {})
    modeler_out = modeler_result.get("output", {})
    coder_out   = coder_result.get("output",   {})

    # ── 提取各 Agent 关键字段 ─────────────────────────────────────
    background    = analyst_out.get("background", "")
    objectives    = analyst_out.get("objectives", [])
    constraints   = analyst_out.get("constraints", [])
    key_variables = analyst_out.get("key_variables", [])

    models             = modeler_out.get("recommended_models", [])
    assumptions        = modeler_out.get("assumptions", [])
    solution_framework = modeler_out.get("solution_framework", "")

    num_results  = coder_out.get("numerical_results", {})
    sub_results  = coder_out.get("sub_results", [])
    num_analysis = coder_out.get("numerical_analysis", "")
    plot_desc    = coder_out.get("plot_description", "")
    image_b64    = coder_out.get("image_base64", "")
    plots        = list(coder_out.get("plots") or ([image_b64] if image_b64 else []))
    plot_descs   = [
        s.get("plot_description", "")
        for s in sub_results
        if isinstance(s, dict) and s.get("plot_description")
    ] or ([plot_desc] if plot_desc else [])
    needs_review = coder_out.get("needs_review", False)

    # ── 构建 abstract_anchors（摘要锚点）─────────────────────────
    key_numbers = {}
    # 优先从完整 sub_results 提取，避免 300 字符截断丢失末尾数值
    for s in sub_results:
        if not isinstance(s, dict):
            continue
        res_dict = s.get("numerical_results", {})
        if isinstance(res_dict, dict):
            kv = res_dict.get("key_values")
            if isinstance(kv, dict):
                key_numbers.update(kv)
            else:
                for k, v in res_dict.items():
                    if k != "result_summary":
                        key_numbers[k] = v
        full_stdout = s.get("output", "")
        for m in re.findall(r'([\u4e00-\u9fff\w]+)[：:=]\s*([-+]?[\d.]+\s*[\u4e00-\u9fff\w%]*)', full_stdout):
            if len(key_numbers) < 10:
                key_numbers.setdefault(m[0], m[1].strip())

    for q_key, q_val in num_results.items():
        result_dict = q_val.get("result", {})
        if isinstance(result_dict, dict):
            kv = result_dict.get("key_values")
            if isinstance(kv, dict):
                key_numbers.update(kv)
            else:
                for k, v in result_dict.items():
                    if k not in ("result_summary", "summary"):
                        key_numbers.setdefault(k, v)
        stdout = q_val.get("stdout", "")
        for m in re.findall(r'[\u4e00-\u9fff\w]+[：:]\s*([\d.]+\s*[\u4e00-\u9fff\w%]*)', stdout):
            if len(key_numbers) < 10:
                key_numbers[f"指标{len(key_numbers)+1}"] = m

    abstract_anchors = {
        "model_names":      [m["name"] for m in models],
        "key_numbers":      key_numbers,
        "constraints_met":  not needs_review,
    }

    return {
        # 来自 Analyst
        "background":    background,
        "objectives":    objectives,
        "constraints":   constraints,
        "key_variables": key_variables,
        # 来自 Modeler
        "models":             models,
        "assumptions":        assumptions,
        "solution_framework": solution_framework,
        # 来自 Coder
        "num_results":          num_results,
        "sub_results":          sub_results,
        "numerical_analysis":   num_analysis,
        "plot_description":     plot_desc,
        "plot_descriptions":    plot_descs,
        "image_base64":         image_b64 or (plots[0] if plots else ""),
        "plots":                plots,
        "needs_review":         needs_review,
        "feedback_note":        feedback_note,
        "contest_mode":         contest_mode,
        # 摘要锚点
        "abstract_anchors":     abstract_anchors,
    }
