"""
utils/exporter.py — 数学建模论文学术交付物导出器

支持 CUMCM (国赛中文 ctexart) 与 MCM/ICM (美赛英文 article + booktabs) 双模板，
将 GraphState 生成并打包完整论文交付物：
  1. Markdown (.md) —— 含完整章节与图表引用
  2. LaTeX (.tex)   —— 自动转换 Markdown 表格为 booktabs 三线表，支持 Overleaf / XeLaTeX 编译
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


def _get_contest_mode(state: dict) -> str:
    mode = (state.get("contest_mode") or "").strip().lower()
    if mode in ("mcm", "icm", "mcm/icm", "en"):
        return "mcm"
    return "cumcm"


def build_markdown_document(
    state: dict,
    figure_rel_paths: list[str] | None = None,
) -> str:
    """将完整建模结果整理为规范 Markdown 论文（支持 CUMCM / MCM 双模板）"""
    w_out = (state.get("writer_result") or {}).get("output", {})
    if not w_out:
        return "# （Writer 结果为空）"

    is_mcm = _get_contest_mode(state) == "mcm"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [f"<!-- Exported at: {ts} | Template: {'MCM/ICM' if is_mcm else 'CUMCM'} -->\n"]

    if is_mcm:
        parts.append("## Summary\n\n" + (w_out.get("abstract") or ""))
        if w_out.get("problem_restatement"):
            parts.append("\n\n## 1. Introduction and Problem Restatement\n\n" + w_out["problem_restatement"])
        assume_block = w_out.get("assumptions_section") or ""
        if w_out.get("notations_table"):
            assume_block = f"{assume_block}\n\n### Notations\n\n{w_out['notations_table']}".strip()
        parts.append("\n\n## 2. Assumptions and Notations\n\n" + assume_block)
        if w_out.get("model_formulation"):
            parts.append("\n\n## 3. Model Formulation and Solution\n\n" + w_out["model_formulation"])
        parts.append("\n\n## 4. Results and Sensitivity Analysis\n\n" + (w_out.get("result_analysis") or ""))
        if figure_rel_paths:
            fig_lines = ["\n\n## Appendix: Figures\n"]
            for i, rel in enumerate(figure_rel_paths, 1):
                fig_lines.append(f"### Figure {i}\n\n![Figure {i}]({rel})\n")
            parts.append("\n".join(fig_lines))
        return "\n".join(parts)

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


# ── Markdown -> LaTeX 转换（含 booktabs 三线表）────────────────────────────────

def _escape_latex_outside_math(text: str) -> str:
    """转义纯文本中的 LaTeX 特殊字符，同时保留 $...$ 与 $$...$$ 公式原样"""
    if not text:
        return ""
    tokens = re.split(r"(\$\$[\s\S]*?\$\$|\$[^$\n]+?\$)", text)
    out: list[str] = []
    for idx, seg in enumerate(tokens):
        if idx % 2 == 1:
            out.append(seg)
            continue
        # Convert Markdown bold **...** and inline code `...` cleanly first
        seg = re.sub(r"\*\*(.+?)\*\*", r"__LATEX_BOLD_OPEN__\1__LATEX_BOLD_CLOSE__", seg)
        seg = re.sub(r"`([^`]+?)`", r"__LATEX_TT_OPEN__\1__LATEX_TT_CLOSE__", seg)
        for ch, esc in (
            ("&", "\\&"),
            ("%", "\\%"),
            ("#", "\\#"),
            ("_", "\\_"),
        ):
            seg = seg.replace(ch, esc)
        seg = (
            seg.replace("__LATEX_BOLD_OPEN__", "\\textbf{")
            .replace("__LATEX_BOLD_CLOSE__", "}")
            .replace("__LATEX_TT_OPEN__", "\\texttt{")
            .replace("__LATEX_TT_CLOSE__", "}")
        )
        out.append(seg)
    return "".join(out)


def _is_md_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and "|" in s[1:-1]


def _is_md_table_sep(line: str) -> bool:
    s = line.strip()
    if not _is_md_table_row(s):
        return False
    cells = [c.strip() for c in s.strip("|").split("|")]
    return all(bool(re.fullmatch(r":?-{2,}:?", c)) for c in cells)


def _split_md_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def markdown_table_to_latex(
    table_lines: list[str],
    caption: str = "",
    label: str = "",
) -> str:
    """将 Markdown 管道表格转换为规范 LaTeX booktabs 三线表"""
    if len(table_lines) < 2:
        return "\n".join(table_lines)

    headers = _split_md_row(table_lines[0])
    body_start = 2 if _is_md_table_sep(table_lines[1]) else 1
    body_rows = [_split_md_row(ln) for ln in table_lines[body_start:] if ln.strip()]

    col_count = max([len(headers)] + [len(r) for r in body_rows])
    # Align: left for text-heavy tables, center for compact last columns
    col_spec = "l" * col_count if col_count <= 4 else ("l" + "c" * (col_count - 1))

    def _fmt_row(cells: list[str], is_header: bool = False) -> str:
        padded = cells + [""] * (col_count - len(cells))
        escaped = [_escape_latex_outside_math(c) for c in padded[:col_count]]
        if is_header:
            escaped = [f"\\textbf{{{c}}}" if c and not c.startswith("\\textbf") else c for c in escaped]
        return " & ".join(escaped) + " \\\\"

    tex_lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
    ]
    if caption:
        tex_lines.append(f"  \\caption{{{_escape_latex_outside_math(caption)}}}")
    if label:
        tex_lines.append(f"  \\label{{{label}}}")
    tex_lines.extend([
        f"  \\begin{{tabular}}{{{col_spec}}}",
        "    \\toprule",
        f"    {_fmt_row(headers, is_header=True)}",
        "    \\midrule",
    ])
    for row in body_rows:
        tex_lines.append(f"    {_fmt_row(row)}")
    tex_lines.extend([
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
    ])
    return "\n".join(tex_lines)


def _md_to_latex_body(text: str, default_table_caption: str = "") -> str:
    """转换 Markdown 标题、列表、粗体、行内公式与 booktabs 三线表到 LaTeX"""
    if not text:
        return ""
    # Normalize \(...\) and \[...\] to $...$ / $$...$$ for clean XeLaTeX compilation
    text = re.sub(r"\\\[([\s\S]*?)\\\]", lambda m: f"\n$$\n{m.group(1).strip()}\n$$\n", text)
    text = re.sub(r"\\\(([\s\S]*?)\\\)", lambda m: f"${m.group(1).strip()}$", text)

    raw_lines = text.splitlines()
    out: list[str] = []
    i = 0
    in_list = False
    in_code = False
    table_idx = 0

    def _close_list():
        nonlocal in_list
        if in_list:
            out.append("\\end{itemize}")
            in_list = False

    while i < len(raw_lines):
        raw = raw_lines[i]
        s = raw.strip()

        if s.startswith("```"):
            _close_list()
            if not in_code:
                out.append("\\begin{verbatim}")
                in_code = True
            else:
                out.append("\\end{verbatim}")
                in_code = False
            i += 1
            continue

        if in_code:
            out.append(raw)
            i += 1
            continue

        # Detect Markdown pipe table block
        if _is_md_table_row(s):
            _close_list()
            tbl_block = [s]
            j = i + 1
            while j < len(raw_lines) and _is_md_table_row(raw_lines[j].strip()):
                tbl_block.append(raw_lines[j].strip())
                j += 1
            if len(tbl_block) >= 2 and _is_md_table_sep(tbl_block[1]):
                table_idx += 1
                cap = default_table_caption or f"Table {table_idx}"
                out.append(markdown_table_to_latex(tbl_block, caption=cap))
                i = j
                continue

        if s.startswith("### "):
            _close_list()
            out.append(f"\\subsubsection*{{{_escape_latex_outside_math(s[4:])}}}")
        elif s.startswith("## "):
            _close_list()
            out.append(f"\\subsection*{{{_escape_latex_outside_math(s[3:])}}}")
        elif s.startswith("# "):
            _close_list()
            out.append(f"\\subsection*{{{_escape_latex_outside_math(s[2:])}}}")
        elif s.startswith("- ") or s.startswith("* "):
            if not in_list:
                out.append("\\begin{itemize}")
                in_list = True
            out.append(f"  \\item {_escape_latex_outside_math(s[2:].strip())}")
        else:
            _close_list()
            out.append(_escape_latex_outside_math(raw))
        i += 1

    _close_list()
    if in_code:
        out.append("\\end{verbatim}")
    return "\n".join(out)


def build_latex_document(
    state: dict,
    figure_rel_paths: list[str] | None = None,
) -> str:
    """生成可直接用于 XeLaTeX / Overleaf 编译的 CUMCM 或 MCM/ICM LaTeX 源码"""
    w_out = (state.get("writer_result") or {}).get("output", {})
    is_mcm = _get_contest_mode(state) == "mcm"
    raw_title = (state.get("problem_text") or (
        "MCM/ICM Mathematical Modeling Paper" if is_mcm else "数学建模竞赛论文"
    )).strip().splitlines()[0][:64]
    title_tex = _escape_latex_outside_math(raw_title)

    abstract = _md_to_latex_body(w_out.get("abstract", ""))
    restatement = _md_to_latex_body(w_out.get("problem_restatement", ""))
    assumptions = _md_to_latex_body(w_out.get("assumptions_section", ""))
    notations_raw = w_out.get("notations_table", "")
    notations_tex = _md_to_latex_body(
        notations_raw,
        default_table_caption="Nomenclature and Notations" if is_mcm else "主要符号说明",
    )
    formulation = _md_to_latex_body(w_out.get("model_formulation", ""))
    analysis = _md_to_latex_body(w_out.get("result_analysis", ""))

    fig_tex = ""
    if figure_rel_paths:
        blocks = []
        for i, rel in enumerate(figure_rel_paths, 1):
            cap = f"Visualization of Numerical Result {i}" if is_mcm else f"求解结果可视化图表 {i}"
            blocks.append(
                "\\begin{figure}[htbp]\n"
                "  \\centering\n"
                f"  \\includegraphics[width=0.82\\textwidth]{{{rel}}}\n"
                f"  \\caption{{{cap}}}\n"
                f"  \\label{{fig:{i}}}\n"
                "\\end{figure}"
            )
        appendix_title = "Appendix: Figures" if is_mcm else "附录：可视化图表"
        fig_tex = f"\n\n\\section*{{{appendix_title}}}\n" + "\n\n".join(blocks)

    if is_mcm:
        notations_block = f"\n\\subsection*{{Notations}}\n{notations_tex}\n" if notations_tex else ""
        return f"""\\documentclass[12pt,letterpaper]{{article}}
\\usepackage{{amsmath,amssymb,booktabs,graphicx,geometry,hyperref}}
\\geometry{{left=1in,right=1in,top=1in,bottom=1in}}

\\title{{{title_tex}}}
\\author{{Generated by MathAgent Studio}}
\\date{{\\today}}

\\begin{{document}}
\\maketitle

\\begin{{abstract}}
{abstract}
\\end{{abstract}}

\\section{{Introduction and Problem Restatement}}
{restatement}

\\section{{Assumptions and Notations}}
{assumptions}
{notations_block}

\\section{{Model Formulation and Solution}}
{formulation}

\\section{{Results and Sensitivity Analysis}}
{analysis}
{fig_tex}

\\end{{document}}
"""

    notations_block = f"\n\\subsection*{{符号说明}}\n{notations_tex}\n" if notations_tex else ""
    return f"""\\documentclass[12pt,a4paper]{{ctexart}}
\\usepackage{{amsmath,amssymb,booktabs,graphicx,geometry,hyperref}}
\\geometry{{left=2.5cm,right=2.5cm,top=2.5cm,bottom=2.5cm}}

\\title{{{title_tex}}}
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
    is_mcm = _get_contest_mode(state) == "mcm"
    doc = Document()

    default_title = "MCM/ICM Mathematical Modeling Paper" if is_mcm else "CUMCM 数学建模论文"
    title_line = (state.get("problem_text") or default_title).strip().splitlines()[0][:64]
    doc.add_heading(title_line, level=0)

    if is_mcm:
        sections = [
            ("Summary", w_out.get("abstract", "")),
            ("1. Introduction & Problem Restatement", w_out.get("problem_restatement", "")),
            ("2. Assumptions and Notations", "\n\n".join(
                p for p in (w_out.get("assumptions_section", ""), w_out.get("notations_table", "")) if p
            )),
            ("3. Model Formulation and Solution", w_out.get("model_formulation", "")),
            ("4. Results & Sensitivity Analysis", w_out.get("result_analysis", "")),
        ]
        app_title = "Appendix: Figures"
        fig_prefix = "Figure"
    else:
        sections = [
            ("摘要", w_out.get("abstract", "")),
            ("一、问题重述与分析", w_out.get("problem_restatement", "")),
            ("二、模型假设与符号说明", "\n\n".join(
                p for p in (w_out.get("assumptions_section", ""), w_out.get("notations_table", "")) if p
            )),
            ("三、模型建立与求解", w_out.get("model_formulation", "")),
            ("四、结果分析与讨论", w_out.get("result_analysis", "")),
        ]
        app_title = "附录：可视化图表"
        fig_prefix = "图"

    for heading, body in sections:
        if not body:
            continue
        doc.add_heading(heading, level=1)
        for para in re.split(r"\n{2,}", body.strip()):
            if para.strip():
                doc.add_paragraph(para.strip())

    if figure_paths:
        doc.add_heading(app_title, level=1)
        for i, fp in enumerate(figure_paths, 1):
            if Path(fp).exists():
                doc.add_paragraph(f"{fig_prefix} {i}")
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

    # 2. 写入 Markdown 与 LaTeX 与 Word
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
