"""
utils/exporter.py — 数学建模论文学术交付物导出器

支持从 GraphState 生成并打包完整论文交付物：
  1. Markdown (.md) —— 含完整章节与图表引用
  2. LaTeX (.tex)   —— 中文 ctexart 排版模板，可直接用于 Overleaf / XeLaTeX
  3. Word (.docx)   —— 使用 python-docx 生成结构化论文与内嵌高清图表
  4. 打包为 .zip     —— 一键下载（paper.md + paper.tex + paper.docx + figures/*.png）
"""
from __future__ import annotations

import base64
import re
import zipfile
from datetime import datetime
from pathlib import Path

import config


def _collect_plots_b64(state: dict) -> list[str]:
    c_out = (state.get("coder_result") or {}).get("output", {})
    plots = list(c_out.get("plots") or [])
    if not plots and c_out.get("image_base64"):
        plots = [c_out["image_base64"]]
    return [p for p in plots if p]


def build_markdown_document(
    state: dict,
    figure_rel_paths: list[str] | None = None,
) -> str:
    """将完整建模结果整理为规范 Markdown 论文"""
    w_out = (state.get("writer_result") or {}).get("output", {})
    if not w_out:
        return "# （Writer 结果为空）"

    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [f"<!-- 导出时间：{ts} -->\n"]

    parts.append("## 摘要\n\n" + (w_out.get("abstract") or ""))

    if w_out.get("problem_restatement"):
        parts.append("\n\n## 一、问题重述与分析\n\n" + w_out["problem_restatement"])

    assume_block = w_out.get("assumptions_section") or ""
    if w_out.get("notations_table"):
        assume_block = f"{assume_block}\n\n### 符号说明\n\n{w_out['notations_table']}".strip()
    parts.append("\n\n## 假设与符号说明\n\n" + assume_block)

    if w_out.get("model_formulation"):
        parts.append("\n\n## 三、模型建立与求解\n\n" + w_out["model_formulation"])

    parts.append("\n\n## 结果分析\n\n" + (w_out.get("result_analysis") or ""))

    if figure_rel_paths:
        fig_lines = ["\n\n## 附录：可视化图表\n"]
        for i, rel in enumerate(figure_rel_paths, 1):
            fig_lines.append(f"### 图 {i}\n\n![图 {i}]({rel})\n")
        parts.append("\n".join(fig_lines))

    return "\n".join(parts)


def _md_to_latex_body(text: str) -> str:
    """轻量转换 Markdown 标题/列表到 LaTeX 段落"""
    if not text:
        return ""
    lines = []
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith("### "):
            lines.append(f"\\subsubsection*{{{s[4:]}}}")
        elif s.startswith("## "):
            lines.append(f"\\subsection*{{{s[3:]}}}")
        elif s.startswith("# "):
            lines.append(f"\\subsection*{{{s[2:]}}}")
        else:
            lines.append(raw)
    return "\n".join(lines)


def build_latex_document(
    state: dict,
    figure_rel_paths: list[str] | None = None,
) -> str:
    """生成可直接用于 XeLaTeX / Overleaf 编译的中文 CUMCM LaTeX 源码"""
    w_out = (state.get("writer_result") or {}).get("output", {})
    problem = (state.get("problem_text") or "数学建模竞赛论文").strip().splitlines()[0][:40]

    abstract = _md_to_latex_body(w_out.get("abstract", ""))
    restatement = _md_to_latex_body(w_out.get("problem_restatement", ""))
    assumptions = _md_to_latex_body(w_out.get("assumptions_section", ""))
    notations = w_out.get("notations_table", "")
    formulation = _md_to_latex_body(w_out.get("model_formulation", ""))
    analysis = _md_to_latex_body(w_out.get("result_analysis", ""))

    fig_tex = ""
    if figure_rel_paths:
        blocks = []
        for i, rel in enumerate(figure_rel_paths, 1):
            blocks.append(
                "\\begin{figure}[htbp]\n"
                "  \\centering\n"
                f"  \\includegraphics[width=0.82\\textwidth]{{{rel}}}\n"
                f"  \\caption{{求解结果可视化图表 {i}}}\n"
                "\\end{figure}"
            )
        fig_tex = "\n\n\\section*{附录：可视化图表}\n" + "\n\n".join(blocks)

    notations_block = (
        f"\n\\subsection*{{符号说明}}\n\\begin{{verbatim}}\n{notations}\n\\end{{verbatim}}\n"
        if notations else ""
    )

    return f"""\\documentclass[12pt,a4paper]{{ctexart}}
\\usepackage{{amsmath,amssymb,booktabs,graphicx,geometry}}
\\geometry{{left=2.5cm,right=2.5cm,top=2.5cm,bottom=2.5cm}}

\\title{{{problem}}}
\\date{{\\today}}

\\begin{{document}}
\\maketitle

\\begin{{abstract}}
{abstract}
\\end{{abstract}}

\\section{{问题重述与分析}}
{restatement}

\\section{{模型假设与符号说明}}
{assumptions}
{notations_block}

\\section{{模型建立与求解}}
{formulation}

\\section{{结果分析与讨论}}
{analysis}
{fig_tex}

\\end{{document}}
"""


def build_docx_document(
    state: dict,
    out_path: str,
    figure_paths: list[str] | None = None,
) -> str:
    """使用 python-docx 生成结构化 Word 文档 (.docx)"""
    from docx import Document
    from docx.shared import Inches

    w_out = (state.get("writer_result") or {}).get("output", {})
    doc = Document()

    title_line = (state.get("problem_text") or "CUMCM 数学建模论文").strip().splitlines()[0][:50]
    doc.add_heading(title_line, level=0)

    sections = [
        ("摘要", w_out.get("abstract", "")),
        ("一、问题重述与分析", w_out.get("problem_restatement", "")),
        ("二、模型假设与符号说明", "\n\n".join(
            p for p in (w_out.get("assumptions_section", ""), w_out.get("notations_table", "")) if p
        )),
        ("三、模型建立与求解", w_out.get("model_formulation", "")),
        ("四、结果分析与讨论", w_out.get("result_analysis", "")),
    ]

    for heading, body in sections:
        if not body:
            continue
        doc.add_heading(heading, level=1)
        for para in re.split(r"\n{2,}", body.strip()):
            if para.strip():
                doc.add_paragraph(para.strip())

    if figure_paths:
        doc.add_heading("附录：可视化图表", level=1)
        for i, fp in enumerate(figure_paths, 1):
            if Path(fp).exists():
                doc.add_paragraph(f"图 {i}")
                doc.add_picture(fp, width=Inches(5.6))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path


def export_deliverable_bundle(
    state: dict,
    export_dir: str | Path | None = None,
) -> str:
    """
    将 paper.md、paper.tex、paper.docx 与 figures/*.png 打包为单一 .zip 文件，
    返回生成的 zip 文件路径。
    """
    base_dir = Path(export_dir) if export_dir else (Path(config.TMP_DIR) / "exports")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bundle_dir = base_dir / f"bundle_{ts}"
    fig_dir = bundle_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. 保存高清 PNG 图表
    fig_abs_paths: list[str] = []
    fig_rel_paths: list[str] = []
    for idx, b64 in enumerate(_collect_plots_b64(state), 1):
        try:
            raw = base64.b64decode(b64)
            fig_path = fig_dir / f"fig_{idx}.png"
            fig_path.write_bytes(raw)
            fig_abs_paths.append(str(fig_path))
            fig_rel_paths.append(f"figures/fig_{idx}.png")
        except Exception:
            continue

    # 2. 写入 Markdown 与 LaTeX
    md_path = bundle_dir / "paper.md"
    tex_path = bundle_dir / "paper.tex"
    docx_path = bundle_dir / "paper.docx"

    md_path.write_text(build_markdown_document(state, fig_rel_paths), encoding="utf-8")
    tex_path.write_text(build_latex_document(state, fig_rel_paths), encoding="utf-8")
    build_docx_document(state, str(docx_path), fig_abs_paths)

    # 3. 打包 zip
    zip_path = base_dir / f"mathagent_deliverable_{ts}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_p in bundle_dir.rglob("*"):
            if file_p.is_file():
                zf.write(file_p, arcname=file_p.relative_to(bundle_dir))

    return str(zip_path)
