from __future__ import annotations
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# 确保本地回环地址（Gradio 自检 startup-events）绕过系统 HTTP/ALL_PROXY 代理
_no_proxy_items = [
    item.strip()
    for item in os.environ.get("NO_PROXY", os.environ.get("no_proxy", "")).split(",")
    if item.strip()
]
for _local_host in ("127.0.0.1", "localhost", "::1"):
    if _local_host not in _no_proxy_items:
        _no_proxy_items.append(_local_host)
os.environ["NO_PROXY"] = ",".join(_no_proxy_items)
os.environ["no_proxy"] = os.environ["NO_PROXY"]

import base64
import io
import json
import textwrap
import traceback
from datetime import datetime
from typing import Generator

import gradio as gr
import pandas as pd

import config
# ── Pipeline 导入 ─────────────────────────────────────────────────────────────
from graph.pipeline import run_pipeline, run_pipeline_stream, run_pipeline_live

# ═════════════════════════════════════════════════════════════════════════════
# 工具函数
# ═════════════════════════════════════════════════════════════════════════════

STAGE_LABELS = {
    "init":          ("初始化",   0),
    "analyst_done":  ("问题分析", 1),
    "modeler_done":  ("建模方案", 2),
    "coder_done":    ("求解代码", 3),
    "writer_done":   ("论文写作", 4),
}

STAGE_ORDER = ["init", "analyst_done", "modeler_done", "coder_done", "writer_done"]


def _progress_html(current_stage: str, needs_review: bool) -> str:
    """顶部进度条 HTML - Gemini 扁平化胶囊风格化包装 (Light 模式)"""
    steps = [
        ("问题分析", "analyst_done"),
        ("建模方案", "modeler_done"),
        ("求解代码", "coder_done"),
        ("论文写作", "writer_done"),
    ]
    current_idx = STAGE_ORDER.index(current_stage) if current_stage in STAGE_ORDER else 0

    items = []
    for i, (label, stage) in enumerate(steps):
        stage_idx = STAGE_ORDER.index(stage)
        if stage_idx < current_idx:
            cls = "step done"
            icon = '<span class="g-icon"></span>'
        elif stage_idx == current_idx:
            cls = "step active"
            icon = '<span class="g-icon pulse"></span>'
        else:
            cls = "step pending"
            icon = '<span class="g-icon empty"></span>'
        items.append(f'<div class="{cls}">{icon}<span class="lbl">{label}</span></div>')

    warn = ""
    if needs_review:
        warn = '<div class="warn">降级断点异常</div>'

    return f"""
<div class="progress-bar">
    <div class="steps-wrapper">{''.join(items)}</div>
    {warn}
</div>
"""


def _safe_get(d: dict, *keys, default=None):
    """多级 .get，任意层为 None / {} 都返回 default"""
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k, default)
        if cur is None:
            return default
    return cur


def _list_to_df(lst: list[str], col: str = "内容") -> pd.DataFrame:
    return pd.DataFrame({col: lst or []})


def _models_to_df(models: list[dict]) -> pd.DataFrame:
    cols = ["name", "applicable_to", "reason", "limitation", "reference_source"]
    if not models:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(models)
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    return df[cols].rename(columns={
        "name": "模型名称", "applicable_to": "适用小问",
        "reason": "推荐理由", "limitation": "局限性",
        "reference_source": "文献来源",
    })


def _b64_to_pil_html(b64_str: str) -> str:
    """将 base64 图片压缩后转为 <img> HTML，限制分辨率与质量以避免大图传输失败"""
    MAX_WIDTH = 800   # 超过此宽度等比缩小
    JPEG_QUALITY = 88 # 保留足够清晰度（坐标轴/公式不模糊）

    try:
        from PIL import Image
        data = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(data))

        # 等比缩小：宽度超限才缩，不放大小图
        if img.width > MAX_WIDTH:
            ratio = MAX_WIDTH / img.width
            img = img.resize(
                (MAX_WIDTH, int(img.height * ratio)),
                Image.LANCZOS,
            )

        # RGBA / 调色板模式 → RGB，透明区域填白，避免转 JPEG 后变黑
        if img.mode in ("RGBA", "P"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            mask = img.split()[-1] if img.mode == "RGBA" else None
            bg.paste(img, mask=mask)
            img = bg
        elif img.mode != "RGB":
            img = img.convert("RGB")

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        enc = base64.b64encode(buf.getvalue()).decode()
        return f'<div class="img-container"><img src="data:image/jpeg;base64,{enc}"></div>'
    except Exception:
        return "<p class='error-msg'>图像数据解码失败</p>"


def _export_markdown(state: dict) -> str:
    """把 writer_result 导出为完整 Markdown 字符串"""
    from utils.exporter import build_markdown_document
    return build_markdown_document(state)


# ═════════════════════════════════════════════════════════════════════════════
# Pipeline 运行（流式更新 UI）
# ═════════════════════════════════════════════════════════════════════════════

def _extract_uploaded_paths(files) -> list[str]:
    """兼容 Gradio File 组件传入的字符串路径或带 .name 属性的对象列表"""
    if not files:
        return []
    if not isinstance(files, (list, tuple)):
        files = [files]
    paths: list[str] = []
    for f in files:
        if isinstance(f, str):
            paths.append(f)
        elif hasattr(f, "name"):
            paths.append(f.name)
    return [p for p in paths if p and Path(p).exists()]


def handle_file_upload(files, problem_text: str, current_state: dict):
    """处理上传的赛题 PDF 与数据附件（csv/xlsx/txt/json/mat）"""
    if current_state is None:
        current_state = {}

    paths = _extract_uploaded_paths(files)
    if not paths:
        new_state = dict(current_state)
        new_state["data_files"] = []
        new_state["data_context"] = ""
        return gr.update(), "未挂载数据附件", new_state

    from utils.data_loader import build_data_context, extract_text_from_pdf
    import uuid

    pdf_texts: list[str] = []
    data_paths: list[str] = []
    for p in paths:
        if Path(p).suffix.lower() == ".pdf":
            try:
                pdf_texts.append(extract_text_from_pdf(p))
            except Exception as e:
                pdf_texts.append(f"（PDF 解析失败 {Path(p).name}: {e}）")
        else:
            data_paths.append(p)

    new_state = dict(current_state)
    session_id = new_state.get("session_id") or str(uuid.uuid4())[:8]
    new_state["session_id"] = session_id

    if data_paths:
        info = build_data_context(data_paths, session_id=session_id)
        new_state["data_files"] = info.get("staged_files", [])
        new_state["data_context"] = info.get("summary", "")
        preview = f"已挂载 {len(info['filenames'])} 个数据附件：\n" + "\n".join(
            f"- {name}" for name in info["filenames"]
        )
    else:
        new_state["data_files"] = []
        new_state["data_context"] = ""
        preview = "仅上传赛题 PDF，未挂载数据附件"

    updated_problem = gr.update()
    if pdf_texts:
        extracted = "\n\n".join(pdf_texts)
        if not (problem_text or "").strip() or problem_text.strip() == DEMO_PROBLEM.strip():
            updated_problem = gr.update(value=extracted)
        else:
            updated_problem = gr.update(value=f"{problem_text.rstrip()}\n\n{extracted}")

    return updated_problem, preview, new_state


def run_and_update(
    problem_text: str,
    current_state: dict,
    initial_state: dict | None = None,
    uploaded_files=None,
) -> Generator:
    if current_state is None:
        current_state = {}
    if not problem_text.strip():
        yield (
            _progress_html("init", False),
            gr.update(value="请输入赛题文本"),
            *([gr.update()] * 19),
            current_state,
        )
        return

    yield (
        _progress_html("init", False),
        gr.update(value="⏳ 正在运行 Pipeline，请稍候…"),
        *([gr.update()] * 19),
        current_state,
    )

    data_files = list(current_state.get("data_files") or [])
    if initial_state is None and uploaded_files:
        extra_data = [
            p for p in _extract_uploaded_paths(uploaded_files)
            if Path(p).suffix.lower() != ".pdf"
        ]
        if extra_data:
            data_files = extra_data

    # 若此前已经预解析过 data_context 且有 session_id，则作为新建初始状态透传给流式管线
    eff_initial = initial_state
    if eff_initial is None and (data_files or current_state.get("data_context")):
        eff_initial = {
            "problem_text":   problem_text,
            "data_files":     data_files,
            "data_context":   current_state.get("data_context", ""),
            "session_id":     current_state.get("session_id", ""),
            "analyst_result": {},
            "modeler_result": {},
            "coder_result":   {},
            "writer_result":  {},
            "human_feedback": {},
            "current_stage":  "init",
            "error_log":      [],
            "needs_review":   False,
        }

    live_logs: list[str] = []
    state = current_state

    def _yield_state(cur_state: dict):
        stage  = cur_state.get("current_stage", "init")
        review = cur_state.get("needs_review", False)

        a_out    = _safe_get(cur_state, "analyst_result", "output", default={})
        df_obj   = _list_to_df(_safe_get(a_out, "objectives",    default=[]), "目标")
        df_con   = _list_to_df(_safe_get(a_out, "constraints",   default=[]), "约束")
        df_var   = _list_to_df(_safe_get(a_out, "key_variables", default=[]), "关键变量")
        raw_subs = _safe_get(a_out, "sub_questions", default=[])
        if raw_subs:
            df_subq = pd.DataFrame([
                {"编号": i + 1, "小问描述": s if isinstance(s, str) else s.get("description", str(s))}
                for i, s in enumerate(raw_subs)
            ])
        else:
            df_subq = pd.DataFrame({"编号": [], "小问描述": []})

        m_out    = _safe_get(cur_state, "modeler_result", "output", default={})
        df_model = _models_to_df(_safe_get(m_out, "recommended_models", default=[]))

        c_out     = _safe_get(cur_state, "coder_result", "output", default={})
        sub_res   = _safe_get(c_out, "numerical_results", default={})
        sub_list  = _safe_get(c_out, "sub_results",       default=[])
        code_md   = _build_code_markdown(sub_list)
        plots     = _safe_get(c_out, "plots", default=[])
        image_b64 = _safe_get(c_out, "image_base64", default="")
        if plots:
            plot_html = "".join(_b64_to_pil_html(p) for p in plots[:6])
        elif image_b64:
            plot_html = _b64_to_pil_html(image_b64)
        else:
            plot_html = "<p style='color:#71717a; font-size:13px; text-align:center; padding:30px 0;'>暂无图表数据</p>"

        w_out    = _safe_get(cur_state, "writer_result", "output", default={})
        abstract = _safe_get(w_out, "abstract",            default="（空）")
        assume_base = _safe_get(w_out, "assumptions_section", default="（空）")
        notations = _safe_get(w_out, "notations_table", default="")
        assume   = f"{assume_base}\n\n### 符号说明\n{notations}" if notations else assume_base
        restatement = _safe_get(w_out, "problem_restatement", default="")
        formulation = _safe_get(w_out, "model_formulation", default="")
        model_sec = "\n\n".join(
            p for p in (
                f"### 一、问题重述与分析\n{restatement}" if restatement else "",
                f"### 三、模型建立与求解\n{formulation}" if formulation else "",
            ) if p
        ) or "（空）"
        result_a = _safe_get(w_out, "result_analysis",     default="（空）")

        log_text = _build_log(cur_state, live_logs=live_logs)
        raw_md   = _export_markdown(cur_state) if stage == "writer_done" else ""
        md_path  = _write_export(cur_state) if stage == "writer_done" else None

        return (
            _progress_html(stage, review),
            gr.update(value=_status_text(cur_state)),
            df_subq,
            df_obj,
            df_con,
            df_var,
            df_model,
            code_md,
            json.dumps(sub_res, ensure_ascii=False, indent=2) if sub_res else "{}",
            plot_html,
            abstract,
            assume,
            model_sec,
            result_a,
            raw_md,
            md_path,
            log_text,
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
            gr.update(value=""),
            cur_state,
        )

    try:
        events = run_pipeline_live(
            problem_text,
            initial_state=eff_initial,
            data_files=data_files if eff_initial is None else None,
        )
        for kind, payload, ev_state in events:
            if kind == "log":
                live_logs.append(f"{datetime.now().strftime('%H:%M:%S')} {payload}")
                yield (
                    gr.update(),
                    gr.update(value=f"⏳ {payload}"),
                    *([gr.update()] * 14),
                    "\n".join(live_logs[-80:]),
                    *([gr.update()] * 5),
                )
            elif kind == "state":
                state = ev_state
                yield _yield_state(state)
            elif kind == "error":
                yield (
                    _progress_html("init", True),
                    gr.update(value=f"❌ Pipeline 崩溃（未被降级捕获）:\n{payload}"),
                    *([gr.update()] * 19),
                    state,
                )
    except Exception:
        err = traceback.format_exc()
        yield (
            _progress_html("init", True),
            gr.update(value=f"❌ Pipeline 崩溃（未被降级捕获）:\n{err}"),
            *([gr.update()] * 19),
            state,
        )


def _build_code_markdown(sub_list: list[dict]) -> str:
    if not sub_list:
        return "（无代码输出）"
    parts = []
    for item in sub_list:
        q = item.get("sub_q", "?")
        code = (item.get("code") or "").rstrip()
        out  = (item.get("output") or item.get("stderr") or "").rstrip()
        verified = item.get("verified")
        note = item.get("verification_note", "")
        badge = ""
        if verified is True:
            badge = f" `[✅ 已校验: {note or '通过'}]`"
        elif verified is False:
            badge = f" `[⚠️ 需复核: {note or '未通过'}]`"
        parts.append(
            f"### Question {q}{badge}\n\n"
            f"```python\n{code}\n```\n\n"
            f"**控制台输出：**\n\n"
            f"```text\n{out or '（无输出）'}\n```"
        )
    return "\n\n---\n\n".join(parts)


def _status_text(state: dict) -> str:
    stage  = state.get("current_stage", "init")
    review = state.get("needs_review", False)
    label  = STAGE_LABELS.get(stage, ("未知", -1))[0]
    suffix = "  |  异常降级" if review else "  |  Pipeline 正常"
    return f"节点状态: {label} {suffix}"


def _sanitize_for_log(obj, key_name: str = ""):
    """递归过滤日志快照中的 base64 图片数据与超长字段，避免日志区被刷屏"""
    if isinstance(obj, dict):
        return {k: _sanitize_for_log(v, k) for k, v in obj.items()}
    if isinstance(obj, list):
        if key_name == "plots":
            return [
                f"<PNG[{i}] base64 omitted, {len(item)} chars>"
                if isinstance(item, str) else _sanitize_for_log(item, key_name)
                for i, item in enumerate(obj, 1)
            ]
        return [_sanitize_for_log(item, key_name) for item in obj]
    if isinstance(obj, str):
        if key_name == "image_base64" and obj:
            return f"<PNG base64 omitted, {len(obj)} chars>"
        if obj.startswith("data:image/"):
            return f"<Image data URI omitted, {len(obj)} chars>"
        if len(obj) > 1500:
            return f"{obj[:300]}... (truncated, {len(obj)} chars)"
    return obj


def _build_log(state: dict, live_logs: list[str] | None = None) -> str:
    lines = [
        f"TIMESTAMP: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"LAST_STAGE: {state.get('current_stage')}",
        f"NEEDS_REVIEW: {state.get('needs_review')}",
        "",
    ]
    if live_logs:
        lines.append("─── LIVE EXECUTION STREAM ───")
        lines.extend(live_logs[-80:])
        lines.append("")
    lines.append("─── ERROR LOG TRACE ───")
    for e in state.get("error_log") or []:
        lines.append(f"[{e.get('stage')}] {e.get('error', '')[:300]}")
    if not state.get("error_log"):
        lines.append("(No logs or warnings registered)")
    sanitized_state = _sanitize_for_log(
        {k: v for k, v in state.items() if k != "error_log"}
    )
    lines += [
        "",
        "─── METADATA GRAPH STATE ───",
        json.dumps(sanitized_state, ensure_ascii=False, indent=2, default=str),
    ]
    return "\n".join(lines)


def _write_export(state: dict) -> str | None:
    """生成完整学术交付包 (.zip: Markdown + LaTeX + Word + 图表)"""
    try:
        from utils.exporter import export_deliverable_bundle
        return export_deliverable_bundle(state)
    except Exception:
        content = _export_markdown(state)
        export_dir = Path(config.TMP_DIR) / "exports"
        try:
            export_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = export_dir / f"mathagent_writer_{ts}.md"
            path.write_text(content, encoding="utf-8")
            return str(path)
        except Exception:
            return None


# ═════════════════════════════════════════════════════════════════════════════
# 预填回调与干预回调
# ═════════════════════════════════════════════════════════════════════════════

def prefill_analyst(state: dict):
    if state is None:
        state = {}
    a_out    = _safe_get(state, "analyst_result", "output", default={})
    obj_text = "\n".join(_safe_get(a_out, "objectives",  default=[]))
    con_text = "\n".join(_safe_get(a_out, "constraints", default=[]))
    return gr.update(value=obj_text), gr.update(value=con_text)


def prefill_modeler(state: dict):
    if state is None:
        state = {}
    m_out  = _safe_get(state, "modeler_result", "output", default={})
    models = _safe_get(m_out, "recommended_models", default=[])
    return gr.update(value=json.dumps(models, ensure_ascii=False, indent=2))


def prefill_coder(state: dict):
    if state is None:
        state = {}
    c_out    = _safe_get(state, "coder_result", "output", default={})
    sub_list = _safe_get(c_out, "sub_results", default=[])
    ids      = ",".join(str(item.get("sub_q", "")) for item in sub_list)
    return gr.update(value=ids)


def rerun_from_analyst(
    override_obj: str,
    override_con: str,
    modeler_note: str,
    state: dict,
) -> Generator:
    if state is None:
        state = {}
    problem_text = state.get("problem_text", "")
    feedback: dict = {"after_analyst": {}}
    if override_obj.strip():
        feedback["after_analyst"]["objectives"] = [l.strip() for l in override_obj.splitlines() if l.strip()]
    if override_con.strip():
        feedback["after_analyst"]["constraints"] = [l.strip() for l in override_con.splitlines() if l.strip()]
    new_state = dict(state)
    new_feedback = dict(new_state.get("human_feedback") or {})
    if modeler_note and modeler_note.strip():
        new_feedback["modeler_note"] = modeler_note.strip()
    else:
        new_feedback.pop("modeler_note", None)
    new_state["human_feedback"] = new_feedback
    if feedback["after_analyst"]:
        new_state.setdefault("analyst_result", {})
        new_state["analyst_result"].setdefault("output", {})
        new_state["analyst_result"]["output"].update(feedback["after_analyst"])
    new_state["current_stage"] = "analyst_done"
    yield from run_and_update(problem_text, new_state, initial_state=new_state)


def rerun_from_modeler(
    override_models: str,
    coder_note: str,
    state: dict,
) -> Generator:
    if state is None:
        state = {}
    problem_text = state.get("problem_text", "")
    new_state = dict(state)
    new_feedback = dict(new_state.get("human_feedback") or {})
    if coder_note and coder_note.strip():
        new_feedback["coder_note"] = coder_note.strip()
    else:
        new_feedback.pop("coder_note", None)
    new_feedback.pop("rerun_sub_questions", None)
    new_state["human_feedback"] = new_feedback
    if override_models.strip():
        try:
            models = json.loads(override_models)
            new_state.setdefault("modeler_result", {})
            new_state["modeler_result"].setdefault("output", {})
            new_state["modeler_result"]["output"]["recommended_models"] = models
        except json.JSONDecodeError:
            pass
    new_state["current_stage"] = "modeler_done"
    yield from run_and_update(problem_text, new_state, initial_state=new_state)


def rerun_from_coder(
    override_rerun: str,
    coder_rerun_note: str,
    state: dict,
) -> Generator:
    if state is None:
        state = {}
    problem_text = state.get("problem_text", "")
    new_state = dict(state)
    new_feedback = dict(new_state.get("human_feedback") or {})
    if override_rerun.strip():
        rerun_ids = sorted({
            int(x.strip()) for x in override_rerun.split(",") if x.strip().isdigit()
        })
        if rerun_ids:
            new_feedback["rerun_sub_questions"] = rerun_ids
        else:
            new_feedback.pop("rerun_sub_questions", None)
    else:
        new_feedback.pop("rerun_sub_questions", None)
    if coder_rerun_note and coder_rerun_note.strip():
        new_feedback["coder_note"] = coder_rerun_note.strip()
    new_state["human_feedback"] = new_feedback
    # 回退到 modeler_done，使 StateGraph 从 coder_node 重新执行选中（或全部）小问
    new_state["current_stage"] = "modeler_done"
    yield from run_and_update(problem_text, new_state, initial_state=new_state)


# ═════════════════════════════════════════════════════════════════════════════
# UI 核心风格：Google Gemini Light 极致纯净白、温润浅灰调色板
# ═════════════════════════════════════════════════════════════════════════════

CSS = """
/* ── 全局核心变量与字体 ────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Noto+Sans+SC:wght@400;500;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root, body, .gradio-container {
    --bg-main: #f8f9fa !important;                 /* Gemini 经典的柔软浅灰蓝底色 */
    --bg-surface: #ffffff !important;              /* 核心画布/卡片：纯白浮现 */
    --bg-surface-variant: #f1f3f4 !important;      /* 浅灰过渡层，用于表格表头 */
    --border-color: #e0e3e9 !important;            /* 极其干净精致的浅银灰线条 */
    --text-primary: #1f1f1f !important;            /* 深黑炭灰主文字 */
    --text-secondary: #5f6368 !important;          /* 次要文本/未激活文字 */
    --color-primary: #1a73e8 !important;           /* Google 标志性 Light 蓝 */
    --color-primary-hover: #1557b0 !important;
    --color-warn: #d93025 !important;              /* 浅色系干预红 */
    --font-sans: 'Inter', 'Noto Sans SC', sans-serif !important;
    --font-mono: 'JetBrains Mono', monospace !important;
    
    background-color: var(--bg-main) !important;
    font-family: var(--font-sans) !important;
    color: var(--text-primary) !important;
}

/* 移除 Gradio 内置的阴影和旧感边框 */
.shadow-sm, .card { box-shadow: none !important; border: none !important; }

/* ── 顶部框架与状态栏 ────────────────────── */
.header-container {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--border-color);
    padding-bottom: 16px;
    margin-bottom: 20px;
}
.brand-title {
    font-size: 20px;
    font-weight: 600;
    color: var(--text-primary);
    letter-spacing: -0.3px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.brand-title span {
    font-size: 12px;
    font-weight: 400;
    color: var(--text-secondary);
    background: var(--bg-surface-variant);
    padding: 2px 8px;
    border-radius: 4px;
    border: 1px solid var(--border-color);
}

/* ── 仿 Gemini 线性进度条 ── */
.progress-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--bg-surface);
    border: 1px solid var(--border-color);
    border-radius: 24px;
    padding: 6px 16px;
    margin-bottom: 24px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.02) !important;
}
.steps-wrapper { display: flex; align-items: center; gap: 24px; }
.step { display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--text-secondary); }
.step.done { color: var(--color-primary); }
.step.active { color: var(--text-primary); font-weight: 500; }
.g-icon { width: 6px; height: 6px; border-radius: 50%; display: inline-block; background: #c4c7c5; }
.step.done .g-icon { background: var(--color-primary); }
.step.active .g-icon { background: var(--color-primary); box-shadow: 0 0 6px var(--color-primary); }
.step.active .g-icon.pulse { animation: g-pulse 1.6s infinite alternate; }
@keyframes g-pulse { 0% { opacity: 0.5; } 100% { opacity: 1; } }
.step.pending .g-icon { background: transparent; border: 1px solid var(--text-secondary); }
.warn { color: var(--color-warn); font-size: 12px; border-left: 1px solid var(--border-color); padding-left: 16px; }

/* ── 双栏横向布局精修 ────────────────────── */
.sidebar-panel {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 16px !important;
    padding: 20px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.02) !important;
}
.workspace-tabs {
    background: transparent !important;
    border: none !important;
}

/* ── Gradio 组件重塑 (Inputs, Textboxes) ── */
.block.py-2 { padding: 0 !important; margin-bottom: 14px !important; }
textarea, input[type="text"] {
    background-color: #ffffff !important;
    border: 1px solid var(--border-color) !important;
    color: var(--text-primary) !important;
    border-radius: 8px !important;
    font-family: var(--font-sans) !important;
    font-size: 13.5px !important;
    padding: 10px 12px !important;
    box-shadow: inset 0 1px 2px rgba(0,0,0,0.02) !important;
}
textarea:focus, input[type="text"]:focus {
    border-color: var(--color-primary) !important;
    box-shadow: 0 0 0 1px var(--color-primary) !important;
}
.gr-label {
    font-size: 12px !important;
    color: var(--text-secondary) !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 6px !important;
}

/* ── 状态栏特定显示区域 ── */
#status-display-box textarea {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    font-size: 13px !important;
    color: var(--color-primary) !important;
    font-weight: 500;
    box-shadow: none !important;
}

/* ── 按钮升级 ────────────────── */
.btn-primary {
    background-color: var(--color-primary) !important;
    color: #ffffff !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    border-radius: 20px !important;
    border: none !important;
    padding: 10px 24px !important;
    transition: background-color 0.2s;
}
.btn-primary:hover { background-color: var(--color-primary-hover) !important; }
.btn-warn {
    background-color: transparent !important;
    border: 1px solid var(--color-warn) !important;
    color: var(--color-warn) !important;
    font-size: 12px !important;
    border-radius: 6px !important;
    padding: 6px 12px !important;
}
.btn-warn:hover { background-color: rgba(217, 48, 37, 0.04) !important; }

/* ── Tab 导航优雅化 ───────────────────────── */
.tab-nav {
    border-bottom: 1px solid var(--border-color) !important;
    gap: 8px !important;
    margin-bottom: 16px !important;
}
.tab-nav button {
    background: transparent !important;
    border: none !important;
    color: var(--text-secondary) !important;
    font-size: 13.5px !important;
    font-weight: 400 !important;
    padding: 8px 16px !important;
    border-radius: 20px !important;
    margin-bottom: -1px;
}
.tab-nav button.selected {
    color: var(--color-primary) !important;
    background: rgba(26, 115, 232, 0.08) !important;
    font-weight: 500 !important;
}

/* ── Dataframe 数据表格美化 ────────────────── */
.dataframe {
    border: 1px solid var(--border-color) !important;
    border-radius: 8px !important;
    overflow: hidden !important;
    background: var(--bg-surface) !important;
}
.dataframe table { width: 100% !important; border-collapse: collapse !important; }
.dataframe thead th {
    background: var(--bg-surface-variant) !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
    font-size: 12px !important;
    border-bottom: 1px solid var(--border-color) !important;
    padding: 10px 12px !important;
}
.dataframe tbody td {
    padding: 10px 12px !important;
    font-size: 13px !important;
    color: var(--text-primary) !important;
    border-bottom: 1px solid var(--border-color) !important;
}

/* ── Accordion 干预机制折叠面板 ─────────────── */
.intervention {
    border: 1px dashed var(--border-color) !important;
    background: var(--bg-main) !important;
    border-radius: 8px !important;
    margin-top: 24px !important;
}
.intervention details summary {
    font-size: 12.5px !important;
    color: var(--color-warn) !important;
    padding: 10px 14px !important;
    font-weight: 500;
}

/* ── 代码块结构美化 ────────────────────────── */
.code-card {
    background: #f8f9fa;
    border: 1px solid var(--border-color);
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 16px;
}
.code-card h3 { font-size: 14px; color: var(--color-primary); margin: 0 0 10px 0; font-weight: 500; }
code, pre, .code-block, .output-title {
    font-family: var(--font-mono) !important;
    font-size: 12.5px !important;
}
.output-title { color: var(--text-secondary); margin-top: 12px; margin-bottom: 4px; font-size: 12px; }

/* ── 图表容器 ── */
.img-container {
    background: var(--bg-surface);
    border: 1px solid var(--border-color);
    border-radius: 8px;
    padding: 12px;
    display: inline-block;
    max-width: 100%;
}
.img-container img { border-radius: 4px; display: block; }

/* ── 日志区 ── */
#log-terminal textarea {
    font-family: var(--font-mono) !important;
    background-color: #1e1e1e !important;
    color: #f8f9fa !important;
    font-size: 12px !important;
    line-height: 1.5 !important;
}

/* ── 论文渲染卡片 ── */
.manuscript-card {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px !important;
    padding: 16px 20px !important;
    margin-bottom: 14px !important;
    line-height: 1.75 !important;
}
.manuscript-section-title {
    font-size: 12px;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.4px;
    margin: 12px 0 6px 2px;
}
"""

DEMO_PROBLEM = textwrap.dedent("""\
    生产计划优化
    某工厂生产两种产品 A 和 B。
    
    每生产 1 件 A 需要 2 小时加工、1 小时装配，利润 40 元。
    
    每生产 1 件 B 需要 1 小时加工、2 小时装配，利润 30 元。
    
    每天总加工时间不超过 100 小时，总装配时间不超过 80 小时。
    
    问：每天应生产 A 和 B 各多少件，才能使总利润最大？
""")


def build_app() -> gr.Blocks:
    with gr.Blocks(title="MathAgent Console") as demo:

        # ── 顶部框架 ────────────────────────────────────────────────────────
        with gr.Row(elem_classes=["header-container"]):
            gr.HTML("""
            <div class="brand-title">
              MathAgent <span>CUMCM Workbench</span>
            </div>
            """)
            status_box = gr.Textbox(
                label="", interactive=False,
                value="Workbench Ready",
                elem_id="status-display-box"
            )

        # ── 线性进度条 ──────────────────────────────────────────────────────
        progress_html = gr.HTML(_progress_html("init", False))

        # ── 全局 State ──────────────────────────────────────────────────────
        app_state = gr.State(value={})

        # ── 桌面端横向双栏栅格系统 ──────────────────────────────────────────
        with gr.Row(equal_height=False):
            
            # 【左控制栏】 - 宽度占比 1/4 (scale=1)
            with gr.Column(scale=1, elem_classes=["sidebar-panel"]):
                problem_input = gr.Textbox(
                    label="Problem Text Input",
                    placeholder="粘贴赛题完整文本描述，或下方上传赛题 PDF...",
                    lines=12,
                    value=DEMO_PROBLEM,
                )
                file_upload = gr.File(
                    label="Problem PDF & Data Attachments (.pdf/.csv/.xlsx/.txt/.json/.mat)",
                    file_count="multiple",
                    file_types=[".pdf", ".csv", ".xlsx", ".xls", ".txt", ".json", ".mat"],
                )
                data_preview = gr.Textbox(
                    label="Mounted Data Summary",
                    value="未挂载数据附件",
                    lines=3,
                    interactive=False,
                )
                btn_run = gr.Button("Execute Pipeline", variant="primary", elem_classes=["btn-primary"])

            # 【右侧主画布】 - 宽度占比 3/4 (scale=3)
            with gr.Column(scale=3, elem_classes=["workspace-tabs"]):
                with gr.Tabs():

                    # ── Tab 1：问题分析 ──────────────────────────────────────────────
                    with gr.Tab("Analysis"):
                        df_sub_questions = gr.Dataframe(label="子问题拆解", interactive=False, wrap=True)
                        with gr.Row():
                            df_objectives  = gr.Dataframe(label="决策优化目标",  interactive=False, wrap=True)
                            df_constraints = gr.Dataframe(label="显隐式约束条件",  interactive=False, wrap=True)
                        df_variables = gr.Dataframe(label="关键特征变量域", interactive=False, wrap=True)

                        with gr.Accordion("Intervention: Modeler Breakpoint Override", open=False, elem_classes=["intervention"]):
                            btn_prefill_analyst  = gr.Button("Fetch Current Analytical State", size="sm")
                            override_objectives  = gr.Textbox(label="覆盖优化目标 (Per line)", lines=3)
                            override_constraints = gr.Textbox(label="覆盖约束条件 (Per line)", lines=3)
                            feedback_modeler_note = gr.Textbox(
                                label="给 Modeler 的自然语言指导（可选，如：第2问优先采用 NSGA-II）",
                                lines=2,
                            )
                            btn_rerun_analyst = gr.Button("Apply & Rerun Modeler", elem_classes=["btn-warn"])

                    # ── Tab 2：建模方案 ──────────────────────────────────────────────
                    with gr.Tab("Modeling Strategy"):
                        df_models = gr.Dataframe(label="算法与模型架构推荐列表", interactive=False, wrap=True)

                        with gr.Accordion("Intervention: Coder Breakpoint Override", open=False, elem_classes=["intervention"]):
                            btn_prefill_modeler = gr.Button("Fetch Current Model JSON", size="sm")
                            gr.Markdown('''格式规范：`[{"name":"...","applicable_to":"...","reason":"...","limitation":"...","reference_source":"..."}]`''')
                            override_models   = gr.Textbox(label="输入重构模型列表 JSON", lines=5)
                            feedback_coder_note = gr.Textbox(
                                label="给 Coder 的自然语言指导（可选，如：使用 scipy.optimize.milp 并输出敏感性分析）",
                                lines=2,
                            )
                            btn_rerun_modeler = gr.Button("Apply & Rerun Coder", elem_classes=["btn-warn"])

                    # ── Tab 3：求解代码 ──────────────────────────────────────────────
                    with gr.Tab("Execution Code"):
                        code_display  = gr.Markdown(label="算法实现源码与断点打印")
                        json_numerical = gr.Textbox(label="数值矩阵结果数据", lines=8, interactive=False)
                        plot_html = gr.HTML("<p style='color:#71717a; font-size:13px;'>等待内核生成可视化图表...</p>")

                        with gr.Accordion("Intervention: Target Task Recalibration", open=False, elem_classes=["intervention"]):
                            btn_prefill_coder = gr.Button("Select All Question Sub-indices", size="sm")
                            override_rerun  = gr.Textbox(label="指定重算的小问索引 (例如 1,3)")
                            feedback_coder_rerun_note = gr.Textbox(
                                label="重算修正指导（可选，如：改用离散整数约束重算）",
                                lines=2,
                            )
                            btn_rerun_coder = gr.Button("Re-execute Selected Index", elem_classes=["btn-warn"])

                    # ── Tab 4：论文写作 ──────────────────────────────────────────────
                    with gr.Tab("Manuscript"):
                        _latex_delims = [
                            {"left": "$$", "right": "$$", "display": True},
                            {"left": "$",  "right": "$",  "display": False},
                        ]
                        gr.HTML('<div class="manuscript-section-title">Abstract / 摘要</div>')
                        txt_abstract = gr.Markdown(
                            value="（等待生成摘要）",
                            latex_delimiters=_latex_delims,
                            container=True,
                            padding=True,
                            buttons=["copy"],
                            elem_classes=["manuscript-card"],
                        )
                        gr.HTML('<div class="manuscript-section-title">Assumptions & Notations / 假设与符号说明</div>')
                        txt_assumptions = gr.Markdown(
                            value="（等待生成假设与符号说明）",
                            latex_delimiters=_latex_delims,
                            container=True,
                            padding=True,
                            buttons=["copy"],
                            elem_classes=["manuscript-card"],
                        )
                        gr.HTML('<div class="manuscript-section-title">Problem Analysis & Model Formulation / 问题重述与模型建立求解</div>')
                        txt_model_formulation = gr.Markdown(
                            value="（等待生成模型建立与求解）",
                            latex_delimiters=_latex_delims,
                            container=True,
                            padding=True,
                            buttons=["copy"],
                            elem_classes=["manuscript-card"],
                        )
                        gr.HTML('<div class="manuscript-section-title">Results & Discussion / 结果分析与讨论</div>')
                        txt_result_analysis = gr.Markdown(
                            value="（等待生成结果分析）",
                            latex_delimiters=_latex_delims,
                            container=True,
                            padding=True,
                            buttons=["copy"],
                            elem_classes=["manuscript-card"],
                        )
                        raw_manuscript = gr.Textbox(visible=False)
                        file_export = gr.File(label="下载论文完整交付包 (.zip: MD / LaTeX / Word / 图表)", interactive=False)
                        btn_copy_paper = gr.Button("Copy Entire Manuscript to Clipboard", variant="secondary")
                        copy_status = gr.HTML("")

                    # ── Tab 5：运行日志 ──────────────────────────────────────────────
                    with gr.Tab("Console Logs"):
                        log_box = gr.Textbox(
                            label="Kernel Internal Logging", lines=24, interactive=False,
                            value="(System dormant. Awaiting pipeline execution...)",
                            elem_id="log-terminal"
                        )

        # ── 输出列表 ────────────────────────────────────────────────────────
        _outputs = [
            progress_html,         # 0
            status_box,            # 1
            df_sub_questions,      # 2
            df_objectives,         # 3
            df_constraints,        # 4
            df_variables,          # 5
            df_models,             # 6
            code_display,          # 7
            json_numerical,        # 8
            plot_html,             # 9
            txt_abstract,          # 10
            txt_assumptions,       # 11
            txt_model_formulation, # 12
            txt_result_analysis,   # 13
            raw_manuscript,        # 14
            file_export,           # 15
            log_box,               # 16
            override_objectives,   # 17
            override_constraints,  # 18
            override_models,       # 19
            override_rerun,        # 20
            app_state,             # 21
        ]

        # ── 事件绑定 ────────────────────────────────────────────────────────
        file_upload.change(
            fn=handle_file_upload,
            inputs=[file_upload, problem_input, app_state],
            outputs=[problem_input, data_preview, app_state],
        )

        btn_run.click(
            fn=run_and_update,
            inputs=[problem_input, app_state, gr.State(None), file_upload],
            outputs=_outputs,
        )

        btn_rerun_analyst.click(
            fn=rerun_from_analyst,
            inputs=[override_objectives, override_constraints, feedback_modeler_note, app_state],
            outputs=_outputs,
        )

        btn_rerun_modeler.click(
            fn=rerun_from_modeler,
            inputs=[override_models, feedback_coder_note, app_state],
            outputs=_outputs,
        )

        btn_rerun_coder.click(
            fn=rerun_from_coder,
            inputs=[override_rerun, feedback_coder_rerun_note, app_state],
            outputs=_outputs,
        )

        btn_prefill_analyst.click(
            fn=prefill_analyst,
            inputs=[app_state],
            outputs=[override_objectives, override_constraints],
        )

        btn_prefill_modeler.click(
            fn=prefill_modeler,
            inputs=[app_state],
            outputs=[override_models],
        )

        btn_prefill_coder.click(
            fn=prefill_coder,
            inputs=[app_state],
            outputs=[override_rerun],
        )

        btn_copy_paper.click(
            fn=None,
            inputs=[raw_manuscript],
            outputs=[copy_status],
            js="""
(full) => {
    return navigator.clipboard.writeText(full || "").then(() => {
        return '<span style="color:#1a73e8; font-size:13px; margin-top:8px; display:block;">Content copied to clipboard successfully.</span>';
    }).catch(() => {
        return '<span style="color:#d93025; font-size:13px; margin-top:8px; display:block;">Copy failed. Please manually select and copy text.</span>';
    });
}
""",
        )

    return demo


if __name__ == "__main__":
    export_root = Path(config.TMP_DIR)
    (export_root / "exports").mkdir(parents=True, exist_ok=True)
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        css=CSS,
        allowed_paths=[str(export_root), str(export_root / "exports")],
    )
