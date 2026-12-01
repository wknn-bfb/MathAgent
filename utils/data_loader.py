"""
utils/data_loader.py — 赛题 PDF 解析与附件数据探查（EDA）

职责：
  1. 提取上传赛题 PDF 的文本内容
  2. 将数据附件（csv / xlsx / txt / json / mat）安全暂存至 session 的 inputs/ 目录
  3. 生成紧凑的结构化数据摘要（列名、维度、缺失值、前几行样例），供 Analyst/Modeler/Coder 消费
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable

import config


SUPPORTED_DATA_EXTS = {".csv", ".xlsx", ".xls", ".txt", ".json", ".mat"}


def _safe_session_id(session_id: str) -> str:
    safe = "".join(c for c in (session_id or "default") if c.isalnum() or c in "-_")
    return safe or "default"


def get_session_inputs_dir(session_id: str) -> Path:
    """获取或创建指定会话的附件输入目录：{TMP_DIR}/session_{id}/inputs"""
    safe_id = _safe_session_id(session_id)
    inputs_dir = Path(config.TMP_DIR) / f"session_{safe_id}" / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    return inputs_dir


def extract_text_from_pdf(pdf_path: str, max_chars: int = 12000) -> str:
    """使用 PyMuPDF 提取赛题 PDF 全文"""
    import fitz

    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF 文件不存在：{pdf_path}")

    doc = fitz.open(str(path))
    try:
        pages = []
        for idx, page in enumerate(doc, 1):
            text = page.get_text("text").strip()
            if text:
                pages.append(f"--- 第 {idx} 页 ---\n{text}")
        full_text = "\n\n".join(pages).strip()
    finally:
        doc.close()

    if len(full_text) > max_chars:
        return full_text[:max_chars] + "\n\n...(PDF 内容过长，已截断)"
    return full_text


def stage_data_files(file_paths: Iterable[str], session_id: str) -> list[str]:
    """将附件文件复制到受控会话 inputs/ 目录，返回暂存后的绝对路径列表"""
    inputs_dir = get_session_inputs_dir(session_id)
    staged: list[str] = []
    for raw in file_paths:
        if not raw:
            continue
        src = Path(raw)
        if not src.exists() or not src.is_file():
            continue
        # 仅保留纯文件名，防止路径穿越
        dst = inputs_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        staged.append(str(dst))
    return staged


def _read_text_auto(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "gbk", "gb18030", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _summarize_dataframe(df, name: str, max_rows: int = 3) -> str:
    rows, cols = df.shape
    col_desc = ", ".join(f"{c}({dt})" for c, dt in zip(df.columns, df.dtypes))
    null_counts = {str(k): int(v) for k, v in df.isna().sum().items() if int(v) > 0}
    null_str = json.dumps(null_counts, ensure_ascii=False) if null_counts else "无"
    preview = df.head(max_rows).to_string(index=False)
    lines = [
        f"  [{name}] 维度={rows}行×{cols}列 | 缺失值={null_str}",
        f"  字段：{col_desc}",
        f"  前{min(max_rows, rows)}行样例：\n{preview}",
    ]
    num_df = df.select_dtypes(include="number")
    if not num_df.empty:
        stats = []
        for col in list(num_df.columns)[:6]:
            s = num_df[col].dropna()
            if not s.empty:
                stats.append(f"{col}:[{s.min():.4g}, {s.max():.4g}], mean={s.mean():.4g}")
        if stats:
            lines.append("  数值范围：" + "; ".join(stats))
    return "\n".join(lines)


def inspect_data_file(file_path: str, max_rows: int = 3) -> str:
    """生成单个数据文件的紧凑结构化摘要"""
    import pandas as pd

    path = Path(file_path)
    ext = path.suffix.lower()
    size_kb = path.stat().st_size / 1024.0 if path.exists() else 0.0
    header = f"文件：{path.name}（{size_kb:.1f} KB）"

    try:
        if ext == ".csv":
            df = None
            for enc in ("utf-8", "utf-8-sig", "gbk", "gb18030"):
                try:
                    df = pd.read_csv(path, encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
            return f"{header}\n{_summarize_dataframe(df, 'CSV', max_rows=max_rows)}"

        if ext in (".xlsx", ".xls"):
            xl = pd.ExcelFile(path)
            sheets = xl.sheet_names[:5]
            parts = [f"{header} | 工作表({len(xl.sheet_names)})：{', '.join(xl.sheet_names)}"]
            for sname in sheets:
                df = xl.parse(sname)
                parts.append(_summarize_dataframe(df, f"Sheet:{sname}", max_rows=max_rows))
            return "\n".join(parts)

        if ext == ".json":
            raw = _read_text_auto(path)
            obj = json.loads(raw)
            if isinstance(obj, dict):
                desc = f"JSON dict，keys={list(obj.keys())[:10]}"
            elif isinstance(obj, list):
                desc = f"JSON list，长度={len(obj)}"
            else:
                desc = f"JSON {type(obj).__name__}"
            return f"{header}\n  {desc}\n  样例：{raw[:400]}"

        if ext == ".mat":
            from scipy.io import loadmat
            mat = loadmat(str(path))
            vars_info = []
            for k, v in mat.items():
                if k.startswith("__"):
                    continue
                shape = getattr(v, "shape", type(v).__name__)
                dtype = getattr(v, "dtype", "")
                vars_info.append(f"{k}: shape={shape} {dtype}".strip())
            return f"{header}\n  MAT 变量：" + (", ".join(vars_info) or "无")

        if ext == ".txt":
            raw = _read_text_auto(path)
            lines = raw.splitlines()
            preview = "\n".join(lines[:15])[:500]
            return f"{header} | 共 {len(lines)} 行\n  内容预览：\n{preview}"

        return f"{header} | 暂不支持自动解析该格式，可在代码中直接从 DATA_DIR 读取"
    except Exception as e:
        return f"{header}\n  （自动探查失败：{e}）"


def build_data_context(
    file_paths: Iterable[str],
    session_id: str | None = None,
    max_chars: int = 3500,
) -> dict:
    """
    批量暂存并探查附件数据文件，返回：
      {
        "staged_files": list[str],
        "filenames":    list[str],
        "summary":      str,
      }
    """
    paths = [p for p in file_paths if p]
    if not paths:
        return {"staged_files": [], "filenames": [], "summary": ""}

    if session_id:
        staged = stage_data_files(paths, session_id)
    else:
        staged = [str(Path(p)) for p in paths if Path(p).exists()]

    if not staged:
        return {"staged_files": [], "filenames": [], "summary": ""}

    summaries = [inspect_data_file(p) for p in staged]
    joined = "\n\n".join(summaries)
    if len(joined) > max_chars:
        joined = joined[:max_chars] + "\n...(数据摘要过长，已截断)"

    return {
        "staged_files": staged,
        "filenames":    [Path(p).name for p in staged],
        "summary":      joined,
    }
