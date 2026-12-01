"""
graph/pipeline.py
Phase 4: LangGraph 编排 —— 串联 Analyst / Modeler / Coder / Writer 四个 Agent

设计原则：
- 异常降级继续（失败置空 + needs_review=True），不立即终止
- human_feedback 字段预留，Phase 5 填充三个干预点
- 节点顺序：analyst → modeler → coder → writer
"""

from __future__ import annotations

import contextvars
import json
import logging
import queue
import threading
import traceback
import uuid
from typing import Any, Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict

# ── 日志 ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("MathAgent.pipeline")


# ── State 定义 ───────────────────────────────────────────────────────────────
class GraphState(TypedDict, total=False):
    problem_text: str  # 用户提交的原始赛题文本
    data_files: list  # 上传的附件数据路径列表
    data_context: str  # 自动探查生成的附件数据摘要（EDA）
    session_id: str  # 沙箱会话 ID（绑定 inputs/ 与中间文件）
    analyst_result: dict  # Analyst Agent 产出的赛题拆解与约束
    modeler_result: dict  # Modeler Agent 产出的数学模型推荐方案
    coder_result: dict  # Coder Agent 在沙箱跑通的代码与数值结果
    writer_result: dict  # Writer Agent 生成的学术摘要与结果分析
    human_feedback: dict  # 用户人工覆盖、修正的干预数据
    current_stage: str  # 当前有向图执行节点（用于断点续跑锚定）
    error_log: list  # 累积捕获的异常日志（保障带病运行）
    needs_review: bool  # 风险标识（True 代表需要人工介入接管）


# ── 节点：安全调用包装 ────────────────────────────────────────────────────────

def _ensure_dict(val) -> dict:
    """LangGraph 节点间传递时可能把 dict 序列化成 JSON 字符串，统一反序列化"""
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


_EVENT_CALLBACK: contextvars.ContextVar[Callable[[str], None] | None] = (
    contextvars.ContextVar("mathagent_event_cb", default=None)
)


def _emit_event(msg: str) -> None:
    cb = _EVENT_CALLBACK.get()
    if cb is not None:
        try:
            cb(msg)
        except Exception:
            pass


def _safe_run(agent_name: str, fn, *args, **kwargs) -> tuple[Any, str | None]:
    """
    包装 Agent 调用，捕获所有异常并返回 (result, error_msg)。
    成功时 error_msg = None；失败时 result = None。
    """
    _emit_event(f"[{agent_name}] 开始执行...")
    try:
        result = fn(*args, **kwargs)
        logger.info("[%s] ✅ 执行成功", agent_name)
        _emit_event(f"[{agent_name}] ✅ 执行完成")
        return result, None
    except Exception:
        err = traceback.format_exc()
        logger.warning("[%s] ❌ 执行失败，已降级\n%s", agent_name, err)
        _emit_event(f"[{agent_name}] ❌ 执行失败，已降级")
        return None, err


# ── 节点函数 ─────────────────────────────────────────────────────────────────

def _prepare_data_context(state: GraphState) -> tuple[str, str]:
    """若存在 data_files 但尚未生成 data_context，则暂存到 session inputs/ 并提取摘要"""
    session_id = state.get("session_id") or str(uuid.uuid4())[:8]
    data_context = state.get("data_context") or ""
    data_files = state.get("data_files") or []
    if data_files and not data_context:
        try:
            from utils.data_loader import build_data_context
            info = build_data_context(data_files, session_id=session_id)
            data_context = info.get("summary", "")
        except Exception as e:
            logger.warning("附件数据探查失败（已降级继续）：%s", e)
    return session_id, data_context


def analyst_node(state: GraphState) -> GraphState:
    """Phase 1 节点：题目分析，Multi-Query RAG（赛题库）"""
    logger.info("▶ analyst_node 开始")

    # 延迟导入，避免启动时依赖未就绪
    from agents.analyst import run_analyst  # type: ignore

    session_id, data_context = _prepare_data_context(state)
    feedback = state.get("human_feedback") or {}
    analyst_note = feedback.get("analyst_note", "")
    cb = _EVENT_CALLBACK.get()

    kwargs: dict[str, Any] = {}
    if data_context:
        kwargs["data_context"] = data_context
    if analyst_note:
        kwargs["feedback_note"] = analyst_note
    if cb is not None:
        kwargs["on_event"] = cb

    result, err = _safe_run("Analyst", run_analyst, state["problem_text"], **kwargs)

    # 防御：run_analyst 若异常降级返回 str，统一包成标准 dict
    if isinstance(result, str):
        result = {"agent": "Analyst", "stage": "problem_analysis", "output": {}, "_raw": result}

    new_error_log = list(state.get("error_log") or [])
    if err:
        new_error_log.append({"stage": "analyst", "error": err})

    return {
        **state,
        "session_id":     session_id,
        "data_context":   data_context,
        "analyst_result": result or {},
        "current_stage":  "analyst_done",
        "error_log":      new_error_log,
        "needs_review":   state.get("needs_review", False) or (err is not None),
    }


def modeler_node(state: GraphState) -> GraphState:
    """Phase 2 节点：数学建模，Hybrid Search RAG（论文库）"""
    logger.info("▶ modeler_node 开始")

    from agents.modeler import run_modeler  # type: ignore

    analyst_result = _ensure_dict(state.get("analyst_result"))
    feedback = state.get("human_feedback") or {}
    modeler_note = feedback.get("modeler_note", "")
    cb = _EVENT_CALLBACK.get()

    kwargs: dict[str, Any] = {}
    if modeler_note:
        kwargs["feedback_note"] = modeler_note
    if cb is not None:
        kwargs["on_event"] = cb

    result, err = _safe_run(
        "Modeler",
        run_modeler,
        analyst_result,
        **kwargs,
    )

    new_error_log = list(state.get("error_log") or [])
    if err:
        new_error_log.append({"stage": "modeler", "error": err})

    return {
        **state,
        "modeler_result": result or {},
        "current_stage":  "modeler_done",
        "error_log":      new_error_log,
        "needs_review":   state.get("needs_review", False) or (err is not None),
    }


def coder_node(state: GraphState) -> GraphState:
    """Phase 3 节点：代码生成，ReAct + MCP 工具，按小问分步"""
    logger.info("▶ coder_node 开始")

    from agents.coder import run_coder  # type: ignore

    analyst_result = _ensure_dict(state.get("analyst_result"))
    modeler_result = _ensure_dict(state.get("modeler_result"))
    feedback       = state.get("human_feedback") or {}
    rerun_targets  = feedback.get("rerun_sub_questions")
    data_files     = state.get("data_files") or []
    data_context   = state.get("data_context") or ""
    session_id     = state.get("session_id") or None

    coder_kwargs: dict[str, Any] = {}
    if rerun_targets:
        coder_kwargs["target_sub_questions"] = rerun_targets
        coder_kwargs["existing_coder_result"] = _ensure_dict(state.get("coder_result"))
    if session_id:
        coder_kwargs["session_id"] = session_id
    if data_files:
        coder_kwargs["data_files"] = data_files
    if data_context:
        coder_kwargs["data_context"] = data_context
    coder_note = feedback.get("coder_note", "")
    if coder_note:
        coder_kwargs["feedback_note"] = coder_note
    cb = _EVENT_CALLBACK.get()
    if cb is not None:
        coder_kwargs["on_event"] = cb

    result, err = _safe_run(
        "Coder",
        run_coder,
        analyst_result,
        modeler_result,
        **coder_kwargs,
    )

    new_error_log = list(state.get("error_log") or [])
    if err:
        new_error_log.append({"stage": "coder", "error": err})

    coder_needs_review = bool((result or {}).get("output", {}).get("needs_review"))
    return {
        **state,
        "coder_result":  result or {},
        "current_stage": "coder_done",
        "error_log":     new_error_log,
        "needs_review":  state.get("needs_review", False) or (err is not None) or coder_needs_review,
    }


def writer_node(state: GraphState) -> GraphState:
    """Phase 4 节点：论文写作，LCEL Chain + 多模态/降级双模式"""
    logger.info("▶ writer_node 开始")

    from agents.writer import run_writer, build_writer_context  # type: ignore

    feedback = state.get("human_feedback") or {}
    writer_note = feedback.get("writer_note", "")
    cb = _EVENT_CALLBACK.get()

    ctx_kwargs: dict[str, Any] = {}
    if writer_note:
        ctx_kwargs["feedback_note"] = writer_note

    writer_context = build_writer_context(
        analyst_result=_ensure_dict(state.get("analyst_result")),
        modeler_result=_ensure_dict(state.get("modeler_result")),
        coder_result=_ensure_dict(state.get("coder_result")),
        **ctx_kwargs,
    )

    run_kwargs: dict[str, Any] = {}
    if writer_note:
        run_kwargs["feedback_note"] = writer_note
    if cb is not None:
        run_kwargs["on_event"] = cb

    result, err = _safe_run(
        "Writer",
        run_writer,
        writer_context,
        **run_kwargs,
    )

    new_error_log = list(state.get("error_log") or [])
    if err:
        new_error_log.append({"stage": "writer", "error": err})

    return {
        **state,
        "writer_result": result or {},
        "current_stage": "writer_done",
        "error_log":     new_error_log,
        "needs_review":  state.get("needs_review", False) or (err is not None),
    }


# ── human_feedback 路由（Phase 5 预留） ───────────────────────────────────────
#
# Phase 5 将在三个干预点插入 interrupt_before / interrupt_after：
#   1. analyst_done  → 补充约束 / 修正小问
#   2. modeler_done  → 替换 / 删除模型
#   3. coder_done    → 标记某小问重跑
#
# 当前 Phase 4：所有条件路由直接返回下一节点（不中断）。
#
def _route_entry(state: GraphState) -> str:
    """根据 current_stage 决定 StateGraph 的断点入口，实现真正的图级断点续跑"""
    stage = state.get("current_stage", "init")
    mapping = {
        "init":         "analyst_node",
        "analyst_done": "modeler_node",
        "modeler_done": "coder_node",
        "coder_done":   "writer_node",
        "writer_done":  END,
    }
    return mapping.get(stage, "analyst_node")


def _route_after_analyst(state: GraphState) -> str:
    return "modeler_node"


def _route_after_modeler(state: GraphState) -> str:
    return "coder_node"


def _route_after_coder(state: GraphState) -> str:
    return "writer_node"


# ── 图构建 ────────────────────────────────────────────────────────────────────
def build_graph(checkpointer=None):
    """
    构建并编译 LangGraph StateGraph。
    支持传入 checkpointer（如 MemorySaver）以及基于 current_stage 的条件入口断点续跑。
    """
    builder = StateGraph(GraphState)

    # 注册节点
    builder.add_node("analyst_node", analyst_node)
    builder.add_node("modeler_node", modeler_node)
    builder.add_node("coder_node",   coder_node)
    builder.add_node("writer_node",  writer_node)

    # 条件入口：支持从 init / analyst_done / modeler_done / coder_done 恢复
    builder.set_conditional_entry_point(
        _route_entry,
        {
            "analyst_node": "analyst_node",
            "modeler_node": "modeler_node",
            "coder_node":   "coder_node",
            "writer_node":  "writer_node",
            END:            END,
        },
    )

    # 边路由
    builder.add_conditional_edges("analyst_node", _route_after_analyst, {"modeler_node": "modeler_node"})
    builder.add_conditional_edges("modeler_node", _route_after_modeler, {"coder_node":   "coder_node"})
    builder.add_conditional_edges("coder_node",   _route_after_coder,   {"writer_node":  "writer_node"})
    builder.add_edge("writer_node", END)

    return builder.compile(checkpointer=checkpointer)


# ── 便捷入口 ──────────────────────────────────────────────────────────────────
def run_pipeline(
    problem_text: str,
    human_feedback: dict | None = None,
    data_files: list[str] | None = None,
) -> GraphState:
    """
    对外暴露的单次运行接口。

    Args:
        problem_text:   赛题原文（字符串）
        human_feedback: Phase 5 干预数据，当前传 None 即可
        data_files:     附件数据文件路径列表（可选）

    Returns:
        最终 GraphState，包含四个 Agent 的结果及 error_log
    """
    graph = build_graph()

    initial_state: GraphState = {
        "problem_text":   problem_text,
        "data_files":     list(data_files or []),
        "data_context":   "",
        "session_id":     str(uuid.uuid4())[:8],
        "analyst_result": {},
        "modeler_result": {},
        "coder_result":   {},
        "writer_result":  {},
        "human_feedback": human_feedback or {},
        "current_stage":  "init",
        "error_log":      [],
        "needs_review":   False,
    }

    logger.info("🚀 Pipeline 启动，problem_text 长度=%d", len(problem_text))
    final_state = graph.invoke(initial_state)
    logger.info(
        "🏁 Pipeline 结束，needs_review=%s，error_log 条数=%d",
        final_state.get("needs_review"),
        len(final_state.get("error_log") or []),
    )
    return final_state



# 节点执行顺序，用于断点续跑时判断跳过逻辑
_NODE_SEQUENCE = [
    (analyst_node, "analyst_done"),
    (modeler_node, "modeler_done"),
    (coder_node,   "coder_done"),
    (writer_node,  "writer_done"),
]

# current_stage → 从哪个索引开始执行（之前的节点跳过）
_STAGE_RESUME_INDEX = {
    "init":          0,
    "analyst_done":  1,
    "modeler_done":  2,
    "coder_done":    3,
    "writer_done":   4,  # 全部完成，不会再执行
}


def run_pipeline_stream(
    problem_text: str,
    human_feedback: dict | None = None,
    initial_state: dict | None = None,
    data_files: list[str] | None = None,
):
    """
    流式运行接口：基于编译后的 LangGraph StateGraph + MemorySaver Checkpointer 执行，
    每个节点完成后立即 yield 当前 GraphState。
    """
    if initial_state is not None:
        state = dict(initial_state)
        state["problem_text"]   = problem_text
        state["human_feedback"] = human_feedback or state.get("human_feedback") or {}
        if data_files is not None:
            state["data_files"] = list(data_files)
            state["data_context"] = ""
        logger.info(
            "🔄 Pipeline 图级断点续跑，当前阶段=%s → 入口=%s",
            state.get("current_stage", "init"),
            _route_entry(state),
        )
    else:
        state = {
            "problem_text":   problem_text,
            "data_files":     list(data_files or []),
            "data_context":   "",
            "session_id":     str(uuid.uuid4())[:8],
            "analyst_result": {},
            "modeler_result": {},
            "coder_result":   {},
            "writer_result":  {},
            "human_feedback": human_feedback or {},
            "current_stage":  "init",
            "error_log":      [],
            "needs_review":   False,
        }
        logger.info("🚀 Pipeline 图流式启动，problem_text 长度=%d", len(problem_text))

    graph = build_graph(checkpointer=MemorySaver())
    thread_id = state.get("session_id") or str(uuid.uuid4())[:8]
    run_cfg = {"configurable": {"thread_id": f"{thread_id}_{uuid.uuid4().hex[:6]}"}}

    for update in graph.stream(state, config=run_cfg, stream_mode="updates"):
        if not isinstance(update, dict):
            continue
        for _node_name, node_state in update.items():
            if isinstance(node_state, dict):
                state = dict(node_state)
                yield dict(state)

    logger.info(
        "🏁 Pipeline 流式结束，needs_review=%s，error_log 条数=%d",
        state.get("needs_review"),
        len(state.get("error_log") or []),
    )


def run_pipeline_live(
    problem_text: str,
    human_feedback: dict | None = None,
    initial_state: dict | None = None,
    data_files: list[str] | None = None,
):
    """
    带实时过程日志的流式运行接口，供 Web UI 实时展示 Coder 工具调用与各阶段进度。

    Yields:
        ("log", msg, current_state)    # 节点内部实时日志行
        ("state", "", new_state)       # 某个图节点完成后的完整 GraphState
    """
    q: queue.Queue = queue.Queue()
    latest_state = dict(initial_state) if initial_state is not None else {
        "problem_text": problem_text,
        "current_stage": "init",
        "needs_review": False,
    }

    def _cb(msg: str) -> None:
        q.put(("log", msg, None))

    def _worker() -> None:
        token = _EVENT_CALLBACK.set(_cb)
        try:
            for st in run_pipeline_stream(
                problem_text,
                human_feedback=human_feedback,
                initial_state=initial_state,
                data_files=data_files,
            ):
                q.put(("state", "", st))
        except Exception:
            q.put(("error", traceback.format_exc(), None))
        finally:
            _EVENT_CALLBACK.reset(token)
            q.put(("done", "", None))

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    while True:
        kind, payload, st = q.get()
        if kind == "done":
            break
        if kind == "state":
            latest_state = st
            yield ("state", "", latest_state)
        elif kind == "log":
            yield ("log", payload, latest_state)
        elif kind == "error":
            yield ("error", payload, latest_state)

# ── __main__ 快速验证（不依赖真实 Agent） ─────────────────────────────────────
if __name__ == "__main__":
    DEMO_PROBLEM = (
        "2023年全国大学生数学建模竞赛 A 题\n"
        "定日镜场的优化设计\n\n"
        "（1）请建立定日镜场的光学效率模型；\n"
        "（2）在给定约束下，优化定日镜的布局以最大化年均光学效率；\n"
        "（3）分析影响效率的关键参数，给出灵敏度分析。\n"
    )
    result = run_pipeline(DEMO_PROBLEM)

    print("\n========== Pipeline 结果摘要 ==========")
    print(f"current_stage : {result['current_stage']}")
    print(f"needs_review  : {result['needs_review']}")
    print(f"error_log     : {result['error_log']}")
    print(f"analyst_result keys  : {list(result['analyst_result'].keys())}")
    print(f"modeler_result keys  : {list(result['modeler_result'].keys())}")
    print(f"coder_result keys    : {list(result['coder_result'].keys())}")
    print(f"writer_result keys   : {list(result['writer_result'].keys())}")