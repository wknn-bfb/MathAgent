"""
agents/coder.py — Coder Agent

职责：
  1. 接收 Modeler Agent 的建模方案
  2. 按小问分步生成代码，每步通过 ReAct 循环执行调试
  3. 自动重试，最多 MAX_RETRY 次
  4. 返回数值结果、图表 base64、numerical_analysis、plot_description

唯一使用 ReAct 模式的 Agent（create_react_agent），原因：
代码执行存在不确定性，需要 Agent 自主判断是否重试、如何修正。
"""

import base64
import json
import re
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

import config
from mcp_server import (
    python_executor as _py_exec,
    plot_generator  as _plot_gen,
    web_search      as _web_search,
    cleanup_session,
)

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent


# ── MCP 工具包装为 LangChain Tool ─────────────────────────────────────────────

@tool
def python_executor(code: str, session_id: str = "default") -> str:
    """
    在隔离沙箱中执行 Python 代码，返回 stdout、stderr、是否成功、耗时。
    变量 TMP_DIR 已预设为受控临时目录，可用于写入中间结果文件。
    适合数值计算、优化求解、数据处理等场景。
    """
    result = _py_exec(code, session_id)
    return json.dumps(result, ensure_ascii=False)


@tool
def plot_generator(code: str, session_id: str = "default") -> str:
    """
    执行 matplotlib 绘图代码，返回 PNG 图片的 base64 编码和图表文字描述。
    代码中不需要调用 plt.show()，图片会自动捕获。
    适合生成折线图、散点图、柱状图、热力图等可视化结果。
    """
    result = _plot_gen(code, session_id)
    # base64 数据太长，截断后返回给 LLM（LLM 只需要知道是否成功）
    display = dict(result)
    if display.get("image_base64"):
        display["image_base64"] = f"<图片已生成，{len(result['image_base64'])} 字符>"
    return json.dumps(display, ensure_ascii=False)


@tool
def web_search(query: str, max_results: int = 3) -> str:
    """
    搜索与赛题相关的背景资料、公式、数据或算法参考。
    适合查找特定领域的实时数据或补充建模所需的背景知识。
    """
    result = _web_search(query, max_results)
    return json.dumps(result, ensure_ascii=False)


TOOLS = [python_executor, plot_generator, web_search]


# ── Prompt ───────────────────────────────────────────────────────────────────

CODER_SYSTEM = """你是一位数学建模竞赛的代码实现专家，擅长将数学模型转化为可执行的 Python 代码。

你有以下工具可以使用：
- python_executor：执行 Python 代码，返回运行结果
- plot_generator：执行 matplotlib 绘图代码，返回图表
- web_search：搜索背景资料或算法参考

工作原则：
1. 每次只实现当前小问的代码，不要一次性写完所有小问
2. 执行代码后仔细检查 stdout 和 stderr，有错误必须修正后重试
3. 数值结果必须有实际意义，不能只打印变量名
4. 生成图表时，图表必须有标题、坐标轴标签，中文标签需设置字体
5. 代码中可用 numpy、scipy、pandas、matplotlib，不要使用网络请求
6. 计算完成后，明确输出最终数值结果和结论

当前任务的建模背景：
{context}"""


# ── LLM 初始化 ────────────────────────────────────────────────────────────────

def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=config.CODER_MODEL,
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.DEEPSEEK_BASE_URL,
        temperature=0.2,   # 代码生成用低温度，减少随机性
    )


# ── 上下文构建 ────────────────────────────────────────────────────────────────

def _build_context(analyst_output: dict, modeler_output: dict) -> str:
    """将 Analyst + Modeler 输出压缩为 Coder 的背景上下文"""
    background   = analyst_output.get("background", "")
    constraints  = analyst_output.get("constraints", [])
    assumptions  = modeler_output.get("assumptions", [])
    framework    = modeler_output.get("solution_framework", "")
    models       = modeler_output.get("recommended_models", [])

    model_summary = "\n".join(
        f"  - {m['name']}：{m.get('reason', '')[:80]}"
        for m in models
    )

    constraint_str = "\n".join(f"  - {c}" for c in constraints[:5])
    assumption_str = "\n".join(f"  - {a}" for a in assumptions[:5])

    return f"""题目背景：{background}

约束条件：
{constraint_str}

建模假设：
{assumption_str}

推荐模型：
{model_summary}

整体求解思路：{framework}"""


def _build_task_prompt(objective: str, model: dict, context: str) -> str:
    """为单个小问构建任务 Prompt"""
    return f"""请为以下小问实现 Python 代码并执行验证：

【当前小问】{objective}

【使用模型】{model.get('name', '适当选择')}
【模型说明】{model.get('reason', '')[:150]}

请按以下步骤进行：
1. 编写实现代码并用 python_executor 执行
2. 检查执行结果，如有错误则修正后重试
3. 执行成功后，用 plot_generator 生成结果可视化图表
4. 最终以 JSON 格式输出结论：
   {{"result_summary": "用一句话描述数值结论", "key_values": {{"指标名": 数值}}}}"""


# ── 结果提取 ──────────────────────────────────────────────────────────────────

def _extract_numerical_results(messages: list) -> dict:
    """
    从 ReAct 消息历史中提取数值结果。
    优先提取 AI 最终消息里的 JSON，其次提取 python_executor 的 stdout。
    """
    results = {}

    # 遍历所有消息，收集 stdout 和 AI 消息中的 JSON
    for msg in reversed(messages):
        if hasattr(msg, 'content') and isinstance(msg.content, str):
            content = msg.content

            # 尝试提取 JSON 格式的结论
            json_match = re.search(r'\{[^{}]*"result_summary"[^{}]*\}', content, re.DOTALL)
            if json_match:
                try:
                    parsed = json.loads(json_match.group())
                    results.update(parsed)
                    break
                except json.JSONDecodeError:
                    pass

            # 提取纯文本结论（fallback）
            if content and len(content) > 20 and not results:
                results["summary"] = content[:300]

    return results


def _extract_tool_outputs(messages: list) -> dict:
    """
    从消息历史中提取工具调用的关键输出与源码：
    - 最后一次成功的 python_executor 代码与 stdout（若无成功则保留最后一次 stderr）
    - 最后一次成功的 plot_generator 代码、plot_path（并读取 PNG base64）和 plot_description
    """
    last_stdout     = ""
    last_stderr     = ""
    last_exec_code  = ""
    last_plot_code  = ""
    last_plot_path  = ""
    last_image_b64  = ""
    last_plot_desc  = ""

    # 建立 tool_call_id -> args 映射，准确对应每次工具调用传入的代码
    call_args_by_id: dict[str, tuple[str, dict]] = {}
    for msg in messages:
        for tc in (getattr(msg, "tool_calls", None) or []):
            tc_id = tc.get("id")
            if tc_id:
                call_args_by_id[tc_id] = (tc.get("name", ""), tc.get("args", {}) or {})

    for msg in messages:
        if hasattr(msg, "content") and hasattr(msg, "name"):
            try:
                data = json.loads(msg.content)
            except (json.JSONDecodeError, TypeError):
                continue

            tool_name = getattr(msg, "name", "") or ""
            tc_id = getattr(msg, "tool_call_id", "")
            _, tc_args = call_args_by_id.get(tc_id, ("", {}))

            if "python_executor" in tool_name or "stdout" in data:
                if tc_args.get("code"):
                    last_exec_code = tc_args["code"]
                if data.get("success"):
                    last_stdout = data.get("stdout", "")
                else:
                    last_stderr = data.get("stderr", "")

            if "plot_generator" in tool_name or "plot_description" in data:
                if data.get("success"):
                    if tc_args.get("code"):
                        last_plot_code = tc_args["code"]
                    last_plot_desc = data.get("plot_description", "")
                    last_plot_path = data.get("plot_path", "") or last_plot_path
                    if last_plot_path and Path(last_plot_path).exists():
                        last_image_b64 = base64.b64encode(
                            Path(last_plot_path).read_bytes()
                        ).decode("utf-8")

    return {
        "stdout":           last_stdout,
        "stderr":           last_stderr,
        "code":             last_exec_code,
        "plot_code":        last_plot_code,
        "plot_path":        last_plot_path,
        "image_base64":     last_image_b64,
        "plot_description": last_plot_desc,
    }


def _generate_numerical_analysis(
    objectives: list[str],
    step_results: list[dict],
    modeler_output: dict,
) -> str:
    """
    调用 LLM 生成 numerical_analysis：
    提取各小问数值结果之间的逻辑关联，不是图表描述，而是数值推理结论。
    降级：若调用失败返回空字符串。
    """
    if not step_results:
        return ""

    # 整理各小问结果摘要
    summaries = []
    for i, (obj, res) in enumerate(zip(objectives, step_results), 1):
        stdout = res.get("stdout", "")[:200]
        summaries.append(f"小问{i}（{obj[:40]}）：{stdout}")

    summary_text = "\n".join(summaries)
    models_text  = ", ".join(
        m["name"] for m in modeler_output.get("recommended_models", [])
    )

    prompt = (
        f"以下是数学建模各小问的计算结果，请用2-3句话分析这些数值结果之间的逻辑关联，"
        f"重点说明各小问结论如何相互支撑、是否满足约束条件、整体方案的优劣。"
        f"不要描述图表外观，只做数值推理。\n\n"
        f"使用的模型：{models_text}\n\n"
        f"各小问结果：\n{summary_text}"
    )

    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,
        )
        resp = client.chat.completions.create(
            model=config.CODER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"（数值分析生成失败：{e}）"


# ── ReAct 单步执行 ────────────────────────────────────────────────────────────

def _run_react_step(
    agent,
    task_prompt: str,
    session_id: str,
    verbose: bool,
    step_label: str,
) -> dict:
    """
    执行单个小问的 ReAct 循环。
    返回该步骤的代码、工具输出及图表路径摘要。
    """
    _log = lambda msg: print(f"[Coder]  {msg}") if verbose else None
    _log(f"{step_label} ReAct 推理中...")

    # 注入 session_id 到工具调用（通过在 prompt 里说明）
    full_prompt = task_prompt + f"\n\n注意：调用工具时 session_id 请使用 \"{session_id}\""

    try:
        result = agent.invoke(
            {"messages": [HumanMessage(content=full_prompt)]},
            config={"recursion_limit": (config.MAX_RETRY + 1) * 4},
        )
        messages = result.get("messages", [])

        tool_outputs = _extract_tool_outputs(messages)
        num_results  = _extract_numerical_results(messages)

        tool_calls = sum(
            1 for m in messages
            if hasattr(m, 'name') and m.name in
               ("python_executor", "plot_generator", "web_search")
        )
        _log(f"  完成，工具调用 {tool_calls} 次")

        return {
            "success":           bool(tool_outputs["stdout"] or num_results),
            "stdout":            tool_outputs["stdout"],
            "stderr":            tool_outputs["stderr"],
            "code":              tool_outputs["code"],
            "plot_code":         tool_outputs["plot_code"],
            "plot_path":         tool_outputs["plot_path"],
            "image_base64":      tool_outputs["image_base64"],
            "plot_description":  tool_outputs["plot_description"],
            "numerical_results": num_results,
            "tool_calls":        tool_calls,
            "messages":          messages,
        }

    except Exception as e:
        _log(f"  ReAct 执行异常：{e}")
        return {
            "success":           False,
            "stdout":            "",
            "stderr":            str(e),
            "code":              "",
            "plot_code":         "",
            "plot_path":         "",
            "image_base64":      "",
            "plot_description":  "",
            "numerical_results": {},
            "tool_calls":        0,
            "messages":          [],
        }


# ── 图表 base64 补充获取 ──────────────────────────────────────────────────────

def _get_real_image_b64(step_results: list[dict], session_id: str) -> tuple[str, str]:
    """
    plot_generator 工具在返回给 LLM 时截断了 base64，
    这里重新找到最后一次成功的绘图代码并执行，获取真实 base64。
    """
    for step in reversed(step_results):
        messages = step.get("messages", [])
        # 找最后一次 plot_generator 调用的 code 参数
        for msg in reversed(messages):
            if hasattr(msg, 'tool_calls'):
                for tc in (msg.tool_calls or []):
                    if tc.get("name") == "plot_generator":
                        code = tc.get("args", {}).get("code", "")
                        if code:
                            result = _plot_gen(code, session_id)
                            if result.get("success"):
                                return (
                                    result.get("image_base64", ""),
                                    result.get("plot_description", ""),
                                )
    return "", ""


# ── 主入口 ────────────────────────────────────────────────────────────────────

def run_coder(
    analyst_result: dict,
    modeler_result: dict,
    verbose: bool = True,
    target_sub_questions: list[int] | None = None,
    existing_coder_result: dict | None = None,
) -> dict:
    """
    运行 Coder Agent。

    参数：
        analyst_result:        run_analyst() 的完整返回值
        modeler_result:        run_modeler() 的完整返回值
        verbose:               是否打印中间步骤日志
        target_sub_questions:  指定重算的小问编号列表（1-based）；为 None 时全量运行
        existing_coder_result: 局部重算时传入的已有 Coder 结果，未选中的小问将直接复用

    返回：
        {
            "agent": "Coder",
            "stage": "code_execution",
            "output": {
                "numerical_results":  dict,   # 各小问数值结论
                "numerical_analysis": str,    # 数值逻辑关联分析
                "plot_description":   str,    # 图表文字描述
                "image_base64":       str,    # 图表 PNG base64
                "code_summary":       str,    # 各步骤代码摘要
                "tmp_files":          list,   # 临时文件路径列表
                "needs_review":       bool,   # 是否需要人工检查
            },
            "tokens_used": int,
            "elapsed_ms":  int,
        }
    """
    start      = time.time()
    prev_out   = (existing_coder_result or {}).get("output", {})
    prev_subs  = {
        item.get("sub_q"): item
        for item in prev_out.get("sub_results", [])
        if isinstance(item, dict) and item.get("sub_q") is not None
    }
    session_id = (existing_coder_result or {}).get("session_id") or str(uuid.uuid4())[:8]
    _log       = lambda msg: print(f"[Coder] {msg}") if verbose else None

    analyst_output = analyst_result.get("output", {})
    modeler_output = modeler_result.get("output", {})

    objectives = analyst_output.get("objectives", [])
    models     = modeler_output.get("recommended_models", [])
    target_set = set(target_sub_questions) if target_sub_questions else None

    _log(f"会话 ID：{session_id}，共 {len(objectives)} 个小问"
         + (f"（仅重算：{sorted(target_set)}）" if target_set else ""))

    # ── 构建 ReAct Agent ──────────────────────────────────────────
    context = _build_context(analyst_output, modeler_output)
    system_prompt = CODER_SYSTEM.format(context=context)

    llm   = _get_llm()
    agent = create_react_agent(llm, TOOLS, prompt=system_prompt)

    # ── 按小问分步执行 ────────────────────────────────────────────
    step_results   = []
    needs_review   = False

    for i, objective in enumerate(objectives):
        sub_q_num  = i + 1
        step_label = f"[小问 {sub_q_num}/{len(objectives)}]"

        if target_set is not None and sub_q_num not in target_set and sub_q_num in prev_subs:
            prev_item = prev_subs[sub_q_num]
            _log(f"{step_label} 复用已有结果")
            plot_path = prev_item.get("plot_path", "")
            img_b64 = ""
            if plot_path and Path(plot_path).exists():
                img_b64 = base64.b64encode(Path(plot_path).read_bytes()).decode("utf-8")
            step_result = {
                "success":           prev_item.get("success", True),
                "stdout":            prev_item.get("output", ""),
                "stderr":            prev_item.get("stderr", ""),
                "code":              prev_item.get("code", ""),
                "plot_code":         prev_item.get("plot_code", ""),
                "plot_path":         plot_path,
                "image_base64":      img_b64,
                "plot_description":  prev_item.get("plot_description", ""),
                "numerical_results": prev_item.get("numerical_results", {}),
                "tool_calls":        0,
                "messages":          [],
            }
            step_results.append(step_result)
            if not step_result["success"]:
                needs_review = True
            continue

        _log(f"{step_label} {objective[:50]}")

        # 找对应的推荐模型（按序号匹配，超出范围取最后一个）
        model = models[i] if i < len(models) else (models[-1] if models else {})

        task_prompt = _build_task_prompt(objective, model, context)
        step_result = _run_react_step(
            agent, task_prompt, session_id, verbose, step_label
        )
        step_results.append(step_result)

        if not step_result["success"]:
            _log(f"  ⚠️  {step_label} 执行结果可能不完整")
            needs_review = True

    # ── 汇总数值结果与 sub_results（对齐前端展示契约）────────────────
    all_numerical = {}
    sub_results   = []
    for i, (obj, step) in enumerate(zip(objectives, step_results), 1):
        key = f"q{i}"
        all_numerical[key] = {
            "objective": obj[:60],
            "result":    step.get("numerical_results", {}),
            "stdout":    step.get("stdout", "")[:300],
        }
        full_code = step.get("code", "")
        if step.get("plot_code"):
            full_code = (
                f"{full_code}\n\n# ── 绘图代码 ──\n{step['plot_code']}"
                if full_code else step["plot_code"]
            )
        sub_results.append({
            "sub_q":            i,
            "objective":        obj,
            "code":             full_code,
            "output":           step.get("stdout", ""),
            "stderr":           step.get("stderr", ""),
            "success":          step.get("success", False),
            "plot_path":        step.get("plot_path", ""),
            "plot_description": step.get("plot_description", ""),
            "numerical_results": step.get("numerical_results", {}),
        })

    # ── 收集所有小问的图表（已在 _run_react_step 从 TMP_DIR 磁盘读取）────
    _log("汇总图表数据...")
    plots     = [s["image_base64"] for s in step_results if s.get("image_base64")]
    plot_desc = next((s["plot_description"] for s in reversed(step_results)
                      if s.get("plot_description")), "")

    # 兼容旧字段：image_base64 取第一张
    image_b64 = plots[0] if plots else ""

    # 兜底：若磁盘读取未命中且消息里有绘图代码，再回退重执行获取
    if not plots:
        _log("未发现磁盘图表，尝试重执行兜底...")
        image_b64, plot_desc_fb = _get_real_image_b64(step_results, session_id)
        if image_b64:
            plots     = [image_b64]
            plot_desc = plot_desc_fb or plot_desc

    # ── 生成 numerical_analysis ───────────────────────────────────
    _log("生成数值分析...")
    numerical_analysis = _generate_numerical_analysis(
        objectives, step_results, modeler_output
    )

    # ── 收集临时文件列表 ──────────────────────────────────────────
    tmp_dir   = Path(config.TMP_DIR) / f"session_{session_id}"
    tmp_files = [str(p) for p in tmp_dir.glob("*")] if tmp_dir.exists() else []

    elapsed_ms = int((time.time() - start) * 1000)
    _log(f"完成，总耗时 {elapsed_ms}ms，needs_review={needs_review}")

    return {
        "agent": "Coder",
        "stage": "code_execution",
        "output": {
            "sub_results":        sub_results,
            "numerical_results":  all_numerical,
            "numerical_analysis": numerical_analysis,
            "plot_description":   plot_desc,
            "plots":              plots,
            "image_base64":       image_b64,
            "code_summary":       f"共执行 {len(objectives)} 个小问，"
                                  f"{sum(s['tool_calls'] for s in step_results)} 次工具调用",
            "tmp_files":          tmp_files,
            "needs_review":       needs_review,
        },
        "tokens_used": len(context) // 3,
        "elapsed_ms":  elapsed_ms,
        "session_id":  session_id,
    }


def cleanup_coder_session(coder_result: dict):
    """清理 Coder Agent 产生的临时文件，由 Orchestrator 在任务结束后调用"""
    session_id = coder_result.get("session_id", "")
    if session_id:
        cleanup_session(session_id)
