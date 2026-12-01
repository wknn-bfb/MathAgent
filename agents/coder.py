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
from utils.llm_factory import create_chat_model, get_cancel_event, track_usage, use_runtime_llm_config

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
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
3. 数值结果必须有实际意义，不能只打印变量名；若提供了附件数据，必须从 DATA_DIR 读取真实数据，禁止编造假数据
4. 若后续小问可能依赖当前小问的参数或中间矩阵，请将关键结果保存至 TMP_DIR（如 q1_result.json 或 .csv）
5. 代码中必须打印约束检验或残差自检（以 "[校验]" 开头），确保无 NaN/inf 且满足题目约束
6. 生成图表时，图表必须有标题、坐标轴标签，不需要手动折腾字体路径（环境已预置中文字体）
7. 代码中可用 numpy、scipy、pandas、matplotlib、pulp、sympy、sklearn，不要使用网络请求

当前任务的建模背景：
{context}"""


# ── LLM 初始化 ────────────────────────────────────────────────────────────────

def _get_llm(llm_config: dict | None = None):
    return create_chat_model("coder", runtime_cfg=llm_config, temperature=0.2)


# ── 上下文构建 ────────────────────────────────────────────────────────────────

def _build_context(
    analyst_output: dict,
    modeler_output: dict,
    data_context: str = "",
    feedback_note: str = "",
) -> str:
    """将 Analyst + Modeler + 附件数据摘要 + 人工指导压缩为 Coder 的背景上下文"""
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

    ctx = f"""题目背景：{background}

约束条件：
{constraint_str}

建模假设：
{assumption_str}

推荐模型：
{model_summary}

整体求解思路：{framework}"""
    if data_context:
        ctx += f"\n\n附件数据（已挂载至环境变量 DATA_DIR，文件名列表为 DATA_FILES）：\n{data_context}"
    if feedback_note:
        ctx += f"\n\n【人工干预指导（请务必遵守）】\n{feedback_note}"
    return ctx


def _format_prior_context(
    objectives: list[str],
    step_results: list[dict],
    session_id: str,
) -> str:
    """汇总已完成的前置小问结论及 TMP_DIR 中产生的中间数据文件，供后续小问衔接"""
    if not step_results:
        return ""

    parts = []
    for idx, step in enumerate(step_results, 1):
        obj = objectives[idx - 1][:50] if idx - 1 < len(objectives) else f"小问{idx}"
        stdout = (step.get("stdout") or "").strip()[:240]
        num_res = step.get("numerical_results") or {}
        parts.append(
            f"- 小问{idx}（{obj}）：\n"
            f"  输出摘要：{stdout or '（无输出）'}\n"
            f"  结构化结论：{json.dumps(num_res, ensure_ascii=False)[:180]}"
        )

    tmp_dir = Path(config.TMP_DIR) / f"session_{session_id}"
    if tmp_dir.exists():
        artifacts = [
            p.name for p in sorted(tmp_dir.iterdir())
            if p.is_file() and not p.name.startswith("plot_")
        ]
        if artifacts:
            parts.append(f"- TMP_DIR 现有中间文件：{artifacts}")

    return "\n".join(parts)


def _build_task_prompt(
    objective: str,
    model: dict,
    context: str,
    sub_q_num: int = 1,
    prior_context: str = "",
    has_data: bool = False,
) -> str:
    """为单个小问构建任务 Prompt（含跨小问衔接与自检要求）"""
    prior_block = (
        f"\n【前置小问计算结果与中间文件（位于 TMP_DIR）】\n{prior_context}\n"
        if prior_context else ""
    )
    data_note = (
        "\n- 本题包含附件数据，请直接通过 os.path.join(DATA_DIR, filename) 读取真实数据，切勿编造模拟数组。"
        if has_data else ""
    )
    return f"""请为以下第 {sub_q_num} 小问实现 Python 代码并执行验证：

【当前小问】{objective}

【使用模型】{model.get('name', '适当选择')}
【模型说明】{model.get('reason', '')[:150]}
{prior_block}
请按以下步骤进行：
1. 编写实现代码并用 python_executor 执行：{data_note}
   - 在代码中打印约束检验或数值合理性自检（格式：`[校验] ...`）
   - 若后续小问可能用到本问结果，请将关键数值/参数写入 `os.path.join(TMP_DIR, "q{sub_q_num}_result.json")`
2. 检查执行结果，如有错误、NaN/inf 或约束不满足，则修正后重试
3. 执行成功后，用 plot_generator 生成结果可视化图表
4. 最终以 JSON 格式输出结论：
   {{"result_summary": "用一句话描述数值结论", "key_values": {{"指标名": 数值}}}}"""


def _extract_constraint_checks(stdout: str) -> list[dict]:
    """从 stdout 中提取以 [校验]/[验证]/[约束]/[check]/[constraint] 开头的约束验算项"""
    if not stdout:
        return []
    checks: list[dict] = []
    fail_re = re.compile(r"(?:不满足|未满足|超限|违背|失败|fail|violated|invalid|false)", re.IGNORECASE)
    ok_re = re.compile(r"(?:满足|通过|ok|pass|valid|true|正常)", re.IGNORECASE)
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        if re.search(r"\[(?:校验|验证|约束|check|constraint)\]", line, re.IGNORECASE):
            label = re.sub(
                r"^\[(?:校验|验证|约束|check|constraint)\]\s*[:：]?\s*",
                "",
                line,
                flags=re.IGNORECASE,
            ).strip()
            has_fail = bool(fail_re.search(label)) and not bool(
                re.search(r"无\s*(?:违背|超限|异常|fail)", label, re.IGNORECASE)
            )
            passed = (not has_fail) or bool(ok_re.search(label) and not has_fail)
            checks.append({"label": label or line, "passed": passed})
    return checks


def _verify_step_programmatic(step_result: dict, has_data: bool = False) -> tuple[bool, str]:
    """
    对单个小问的求解结果做程序化合理性校验（Critic）：
      1. 必须成功产出 stdout 或结构化数值结论
      2. stdout / 结论中不得出现 NaN / Inf / Traceback
      3. stdout 中应包含至少一个有效数值，且 [校验] 行不得出现不满足/超限
      4. 若提供数据附件，检查代码是否实际访问了 DATA_DIR / DATA_FILES / 文件读取 API
    """
    stdout = (step_result.get("stdout") or "").strip()
    stderr = (step_result.get("stderr") or "").strip()
    code   = (step_result.get("code") or "")
    num_res = step_result.get("numerical_results") or {}

    if not step_result.get("success"):
        return False, f"代码执行未成功：{stderr[:160] or '无有效 stdout 输出'}"

    if not stdout and not num_res:
        return False, "未产生控制台输出或结构化数值结果"

    combined = f"{stdout}\n{json.dumps(num_res, ensure_ascii=False)}"
    if "traceback (most recent call last)" in combined.lower():
        return False, "输出包含异常堆栈 Traceback，需检查代码稳定性"

    # 排除自检说明标签（如 "无 NaN/inf: True"、"no nan"），仅检测真实数值 NaN / Inf
    cleaned_check = re.sub(
        r"(?:无|没有|不含|no)\s*nan(?:/inf)?|nan/inf",
        "",
        combined,
        flags=re.IGNORECASE,
    )
    if re.search(r"(?:^|[:=,\[\(\s])-?(?:nan|inf)(?:[,\]\)\s]|$)", cleaned_check, re.IGNORECASE | re.MULTILINE):
        return False, "输出包含 NaN / Inf，需检查数值稳定性"

    checks = _extract_constraint_checks(stdout)
    failed_checks = [c["label"] for c in checks if not c["passed"]]
    if failed_checks:
        return False, f"约束验算未通过：{failed_checks[0][:100]}"

    if not re.search(r"\d", combined):
        return False, "输出中未包含任何具体数值"

    if has_data and code:
        used_io = any(
            kw in code
            for kw in ("DATA_DIR", "DATA_FILES", "TMP_DIR", "read_csv", "read_excel", "loadmat", "open(")
        )
        if not used_io:
            return False, "题目附带了真实数据文件，但代码中未读取 DATA_DIR/DATA_FILES 中的数据"

    if checks:
        return True, f"通过数值与约束校验（{len(checks)} 项验算全通过）"
    return True, "通过数值与约束基本校验"


def _build_verify_fix_prompt(objective: str, reason: str, prev_code: str, prev_stdout: str) -> str:
    """构建自检失败后的针对性修复 Prompt"""
    return f"""上一轮求解未能通过自检，请针对以下问题修正代码并重新执行验证：

【当前小问】{objective}
【自检未通过原因】{reason}
【上一轮代码片段】
```python
{prev_code[:1200]}
```
【上一轮输出】{prev_stdout[:400]}

请务必修复上述问题，使用 python_executor 重新运行并打印 `[校验]` 结果，然后输出最终 JSON 结论。"""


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
        llm = create_chat_model("coder", temperature=0.3, max_tokens=200)
        resp = llm.invoke(prompt)
        return str(getattr(resp, "content", resp)).strip()
    except Exception as e:
        return f"（数值分析生成失败：{e}）"


# ── ReAct 单步执行 ────────────────────────────────────────────────────────────

def _run_react_step(
    agent,
    task_prompt: str,
    session_id: str,
    verbose: bool,
    step_label: str,
    on_event=None,
    cancel_event=None,
) -> dict:
    """
    执行单个小问的 ReAct 循环（支持实时工具调用事件回调与取消检测）。
    返回该步骤的代码、工具输出及图表路径摘要。
    """
    def _log(msg: str):
        line = f"[Coder] {msg}"
        if verbose:
            print(line)
        if on_event:
            on_event(line)

    _log(f"{step_label} ReAct 推理中...")

    # 注入 session_id 到工具调用（通过在 prompt 里说明）
    full_prompt = task_prompt + f"\n\n注意：调用工具时 session_id 请使用 \"{session_id}\""
    run_cfg = {"recursion_limit": (config.MAX_RETRY + 1) * 4}

    try:
        if hasattr(agent, "stream") and (on_event is not None or cancel_event is not None):
            messages = []
            seen_msg_keys: set[str] = set()

            def _record_messages(msgs: list):
                for m in msgs:
                    msg_id = getattr(m, "id", None)
                    key = str(msg_id) if msg_id else f"{type(m).__name__}:{id(m)}"
                    if key in seen_msg_keys:
                        continue
                    seen_msg_keys.add(key)
                    messages.append(m)
                    for tc in (getattr(m, "tool_calls", None) or []):
                        _log(f"  {step_label} 调用工具: {tc.get('name')}")
                    if getattr(m, "name", None):
                        _log(f"  {step_label} 工具返回: {m.name}")

            for chunk in agent.stream(
                {"messages": [HumanMessage(content=full_prompt)]},
                config=run_cfg,
                stream_mode="updates",
            ):
                if cancel_event is not None and cancel_event.is_set():
                    _log(f"  {step_label} 收到中止信号，停止 ReAct 循环")
                    break
                if not isinstance(chunk, dict):
                    continue
                for _node_name, payload in chunk.items():
                    if isinstance(payload, dict):
                        _record_messages(payload.get("messages") or [])
                    elif isinstance(payload, list):
                        # 嵌套 LangGraph 上下文下 stream_mode 可能退化为 values（直接返回消息列表）
                        _record_messages(payload)
        else:
            result = agent.invoke(
                {"messages": [HumanMessage(content=full_prompt)]},
                config=run_cfg,
            )
            messages = result.get("messages", [])

        tool_outputs = _extract_tool_outputs(messages)
        num_results  = _extract_numerical_results(messages)

        tool_calls = sum(
            1 for m in messages
            if hasattr(m, 'name') and m.name in
               ("python_executor", "plot_generator", "web_search")
        )
        _log(f"  {step_label} 完成，工具调用 {tool_calls} 次")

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
    session_id: str | None = None,
    data_files: list[str] | None = None,
    data_context: str = "",
    feedback_note: str = "",
    on_event=None,
    llm_config: dict | None = None,
    cancel_event=None,
) -> dict:
    """
    运行 Coder Agent。

    参数：
        analyst_result:        run_analyst() 的完整返回值
        modeler_result:        run_modeler() 的完整返回值
        verbose:               是否打印中间步骤日志
        target_sub_questions:  指定重算的小问编号列表（1-based）；为 None 时全量运行
        existing_coder_result: 局部重算时传入的已有 Coder 结果，未选中的小问将直接复用
        session_id:            外部已暂存附件的会话 ID（可选）
        data_files:            附件文件路径列表（可选，将自动暂存至 session inputs/）
        data_context:          附件数据结构摘要（可选）

    返回：
        {
            "agent": "Coder",
            "stage": "code_execution",
            "output": {
                "sub_results":        list,   # 各小问代码、输出与校验状态
                "numerical_results":  dict,   # 各小问数值结论
                "numerical_analysis": str,    # 数值逻辑关联分析
                "plot_description":   str,    # 图表文字描述
                "plots":              list,   # 全部图表 PNG base64
                "image_base64":       str,    # 首张图表 PNG base64
                "code_summary":       str,    # 各步骤代码摘要
                "tmp_files":          list,   # 临时文件路径列表
                "needs_review":       bool,   # 是否需要人工检查
            },
            "tokens_used": int,
            "elapsed_ms":  int,
        }
    """
    if cancel_event is None:
        cancel_event = get_cancel_event()
    start      = time.time()
    prev_out   = (existing_coder_result or {}).get("output", {})
    prev_subs  = {
        item.get("sub_q"): item
        for item in prev_out.get("sub_results", [])
        if isinstance(item, dict) and item.get("sub_q") is not None
    }
    session_id = (
        session_id
        or (existing_coder_result or {}).get("session_id")
        or str(uuid.uuid4())[:8]
    )
    def _log(msg: str):
        line = f"[Coder] {msg}"
        if verbose:
            print(line)
        if on_event:
            on_event(line)

    if data_files:
        from utils.data_loader import build_data_context
        staged_info = build_data_context(data_files, session_id=session_id)
        if not data_context:
            data_context = staged_info.get("summary", "")

    inputs_dir = Path(config.TMP_DIR) / f"session_{session_id}" / "inputs"
    has_data = bool(data_files) or (inputs_dir.exists() and any(inputs_dir.iterdir()))

    analyst_output = analyst_result.get("output", {})
    modeler_output = modeler_result.get("output", {})

    objectives = analyst_output.get("objectives", [])
    models     = modeler_output.get("recommended_models", [])
    target_set = set(target_sub_questions) if target_sub_questions else None

    _log(f"会话 ID：{session_id}，共 {len(objectives)} 个小问"
         + (f"（仅重算：{sorted(target_set)}）" if target_set else ""))

    # ── 构建 ReAct Agent（绑定运行时 LLM 配置与 Token 统计）────────
    context = _build_context(
        analyst_output,
        modeler_output,
        data_context=data_context,
        feedback_note=feedback_note,
    )
    system_prompt = CODER_SYSTEM.format(context=context)

    cancelled = False
    step_results = []
    needs_review = False

    with use_runtime_llm_config(llm_config), track_usage() as usage:
        llm   = _get_llm()
        agent = create_react_agent(llm, TOOLS, prompt=system_prompt)

        # ── 按小问分步执行（含跨小问传递 + 求解自检 + 取消检查）─────────
        for i, objective in enumerate(objectives):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                needs_review = True
                _log("收到中止信号，终止后续小问求解")
                break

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
                    "verified":          prev_item.get("verified", prev_item.get("success", True)),
                    "verification_note": prev_item.get("verification_note", "复用已有结果"),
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
                if not step_result["verified"]:
                    needs_review = True
                continue

            _log(f"{step_label} {objective[:50]}")

            model = models[i] if i < len(models) else (models[-1] if models else {})
            prior_context = _format_prior_context(objectives, step_results, session_id)
            task_prompt = _build_task_prompt(
                objective,
                model,
                context,
                sub_q_num=sub_q_num,
                prior_context=prior_context,
                has_data=has_data,
            )
            step_result = _run_react_step(
                agent,
                task_prompt,
                session_id,
                verbose,
                step_label,
                on_event=on_event,
                cancel_event=cancel_event,
            )

            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                needs_review = True
                step_result["verified"] = False
                step_result["verification_note"] = "用户已中止"
                step_results.append(step_result)
                break

            # ── 求解自检与一次定向修正 ──────────────────────────────────
            verified, verify_note = _verify_step_programmatic(step_result, has_data=has_data)
            if not verified and not (cancel_event is not None and cancel_event.is_set()):
                _log(f"  ⚠️  {step_label} 自检未通过：{verify_note}，尝试一次定向修正...")
                fix_prompt = _build_verify_fix_prompt(
                    objective, verify_note, step_result.get("code", ""), step_result.get("stdout", "")
                )
                fixed_step = _run_react_step(
                    agent,
                    fix_prompt,
                    session_id,
                    verbose,
                    f"{step_label}[修正]",
                    on_event=on_event,
                    cancel_event=cancel_event,
                )
                if not fixed_step.get("image_base64") and step_result.get("image_base64"):
                    fixed_step["image_base64"] = step_result["image_base64"]
                    fixed_step["plot_path"] = step_result.get("plot_path", "")
                    fixed_step["plot_code"] = step_result.get("plot_code", "")
                    fixed_step["plot_description"] = step_result.get("plot_description", "")
                fixed_step["tool_calls"] = step_result.get("tool_calls", 0) + fixed_step.get("tool_calls", 0)
                step_result = fixed_step
                verified, verify_note = _verify_step_programmatic(step_result, has_data=has_data)

            step_result["verified"] = verified
            step_result["verification_note"] = verify_note
            step_results.append(step_result)

            if not verified:
                _log(f"  ⚠️  {step_label} 自检仍需人工复核：{verify_note}")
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
            checks = _extract_constraint_checks(step.get("stdout", ""))
            sub_results.append({
                "sub_q":             i,
                "objective":         obj,
                "code":              full_code,
                "output":            step.get("stdout", ""),
                "stderr":            step.get("stderr", ""),
                "success":           step.get("success", False),
                "verified":          step.get("verified", step.get("success", False)),
                "verification_note": step.get("verification_note", ""),
                "constraint_checks": checks,
                "plot_path":         step.get("plot_path", ""),
                "plot_description":  step.get("plot_description", ""),
                "image_base64":      step.get("image_base64", ""),
                "numerical_results": step.get("numerical_results", {}),
            })

        # ── 收集所有小问的图表（已在 _run_react_step 从 TMP_DIR 磁盘读取）────
        _log("汇总图表数据...")
        plots     = [s["image_base64"] for s in step_results if s.get("image_base64")]
        plot_desc = next((s["plot_description"] for s in reversed(step_results)
                          if s.get("plot_description")), "")
        image_b64 = plots[0] if plots else ""

        if not plots and not cancelled:
            _log("未发现磁盘图表，尝试重执行兜底...")
            image_b64, plot_desc_fb = _get_real_image_b64(step_results, session_id)
            if image_b64:
                plots     = [image_b64]
                plot_desc = plot_desc_fb or plot_desc

        # ── 生成 numerical_analysis ───────────────────────────────────
        if cancelled:
            numerical_analysis = "（任务已被用户中止，仅保留已完成小问结果）"
        else:
            _log("生成数值分析...")
            numerical_analysis = _generate_numerical_analysis(
                objectives, step_results, modeler_output
            )

    # ── 收集临时文件列表 ──────────────────────────────────────────
    tmp_dir   = Path(config.TMP_DIR) / f"session_{session_id}"
    tmp_files = [str(p) for p in tmp_dir.glob("*")] if tmp_dir.exists() else []

    elapsed_ms = int((time.time() - start) * 1000)
    _log(f"完成，总耗时 {elapsed_ms}ms，needs_review={needs_review}")

    usage_dict = usage.to_dict()
    tokens_used = usage_dict["total_tokens"] or (len(context) // 3)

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
            "code_summary":       f"共执行 {len(step_results)}/{len(objectives)} 个小问，"
                                  f"{sum(s['tool_calls'] for s in step_results)} 次工具调用",
            "tmp_files":          tmp_files,
            "needs_review":       needs_review,
            "cancelled":          cancelled,
        },
        "tokens_used": tokens_used,
        "usage":       usage_dict,
        "elapsed_ms":  elapsed_ms,
        "session_id":  session_id,
    }


def cleanup_coder_session(coder_result: dict):
    """清理 Coder Agent 产生的临时文件，由 Orchestrator 在任务结束后调用"""
    session_id = coder_result.get("session_id", "")
    if session_id:
        cleanup_session(session_id)


def execute_custom_subquestion_code(
    session_id: str,
    sub_q: int,
    full_code: str,
    objective: str = "",
    existing_sub: dict | None = None,
    has_data: bool = False,
) -> dict:
    """
    免 LLM 直接在 MCP 安全沙箱执行用户微调后的单小问 Python / 绘图代码，
    自动解析约束验算状态并更新图表。
    """
    marker = "# ── 绘图代码 ──"
    if marker in full_code:
        solve_part, plot_part = full_code.split(marker, 1)
    else:
        solve_part, plot_part = full_code, ""

    exec_stdout = ""
    exec_stderr = ""
    exec_success = True

    if solve_part.strip():
        py_res = _py_exec(solve_part.strip(), session_id=session_id)
        exec_stdout = py_res.get("stdout", "")
        exec_stderr = py_res.get("stderr", "")
        exec_success = bool(py_res.get("success"))

    prev = existing_sub or {}
    plot_path = prev.get("plot_path", "")
    plot_desc = prev.get("plot_description", "")
    image_b64 = prev.get("image_base64", "")

    # If dedicated plot section exists OR single script draws with plt without marker, refresh PNG
    should_plot = bool(plot_part.strip()) or (
        exec_success and ("plt." in full_code or "matplotlib" in full_code)
    )
    if should_plot and exec_success:
        plot_src = (plot_part.strip() or solve_part.strip())
        # Strip interactive plt.show() which can interfere in headless Agg capture
        plot_src = re.sub(r"plt\.show\s*\(\s*\)", "", plot_src)
        plot_res = _plot_gen(plot_src, session_id=session_id)
        if plot_res.get("success"):
            image_b64 = plot_res.get("image_base64", "") or image_b64
            plot_path = plot_res.get("plot_path", "") or plot_path
            plot_desc = plot_res.get("plot_description", "") or plot_desc
        elif plot_part.strip():
            exec_success = False
            plot_err = plot_res.get("stderr", "")
            exec_stderr = f"{exec_stderr}\n[Plot Error] {plot_err}".strip()

    step_probe = {
        "success": exec_success,
        "stdout": exec_stdout,
        "stderr": exec_stderr,
        "code": full_code,
        "numerical_results": prev.get("numerical_results", {}),
    }
    verified, verify_note = _verify_step_programmatic(step_probe, has_data=has_data)
    checks = _extract_constraint_checks(exec_stdout)

    return {
        "sub_q":             sub_q,
        "objective":         objective or prev.get("objective", f"小问 {sub_q}"),
        "code":              full_code,
        "output":            exec_stdout,
        "stderr":            exec_stderr,
        "success":           exec_success,
        "verified":          verified,
        "verification_note": verify_note,
        "constraint_checks": checks,
        "plot_path":         plot_path,
        "plot_description":  plot_desc,
        "image_base64":      image_b64,
        "numerical_results": prev.get("numerical_results", {}),
    }
