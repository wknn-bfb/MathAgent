import demoSessionsRaw from "@/data/demo_sessions.json";
import type { ContestMode, DemoItem, Session, SessionSummary } from "@/types/mathagent";

type RawDemoEntry = Session & { demo_key: string };

const RAW_DEMOS = demoSessionsRaw as unknown as RawDemoEntry[];

export const STATIC_DEMO_SESSIONS: Session[] = RAW_DEMOS.map((d) => ({
  id: d.id,
  title: d.title,
  problem_text: d.problem_text,
  preset_id: d.preset_id,
  status: d.status,
  current_stage: d.current_stage,
  execution_mode: d.execution_mode,
  needs_review: d.needs_review,
  metrics: d.metrics,
  state: d.state,
  logs: d.logs,
  llm_meta: {},
  created_at: d.created_at,
  updated_at: d.updated_at,
}));

export const STATIC_DEMO_ITEMS: DemoItem[] = RAW_DEMOS.map((d) => {
  const models = (d.state?.modeler_result?.output?.recommended_models || []).map((m) => m.name);
  return {
    demo_key: d.demo_key,
    title: d.title,
    contest_mode: (d.state?.contest_mode as ContestMode) || "cumcm",
    models,
    problem_preview: d.problem_text.slice(0, 90),
  };
});

export const STATIC_DEMO_SUMMARIES: SessionSummary[] = STATIC_DEMO_SESSIONS.map((s) => ({
  id: s.id,
  title: s.title,
  preset_id: s.preset_id,
  status: s.status,
  current_stage: s.current_stage,
  execution_mode: s.execution_mode,
  needs_review: s.needs_review,
  problem_preview: s.problem_text.slice(0, 100),
  metrics: s.metrics,
  models: (s.state?.modeler_result?.output?.recommended_models || []).map((m) => m.name),
  created_at: s.created_at,
  updated_at: s.updated_at,
}));

function mdTableToBooktabs(tableLines: string[]): string {
  if (tableLines.length < 2) return tableLines.join("\n");
  const parseRow = (ln: string) =>
    ln
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((c) => c.trim());
  const headers = parseRow(tableLines[0]);
  const rows = tableLines.slice(2).map(parseRow);
  const cols = "l".repeat(headers.length || 3);
  return [
    "\\begin{table}[htbp]",
    "  \\centering",
    `  \\begin{tabular}{${cols}}`,
    "    \\toprule",
    `    ${headers.map((h) => `\\textbf{${h}}`).join(" & ")} \\\\`,
    "    \\midrule",
    ...rows.map((r) => `    ${r.join(" & ")} \\\\`),
    "    \\bottomrule",
    "  \\end{tabular}",
    "\\end{table}",
  ].join("\n");
}

/** Client-side Markdown & LaTeX fallback generator for Static Demo download */
export function buildClientPaperExport(session: Session): { markdown: string; latex: string } {
  const w = session.state?.writer_result?.output || {};
  const isMcm = session.state?.contest_mode === "mcm";
  const markdown = isMcm
    ? [
        `## Summary\n\n${w.abstract || ""}`,
        `## 1. Introduction & Problem Restatement\n\n${w.problem_restatement || ""}`,
        `## 2. Assumptions and Notations\n\n${w.assumptions_section || ""}\n\n${w.notations_table || ""}`,
        `## 3. Model Formulation and Solution\n\n${w.model_formulation || ""}`,
        `## 4. Results & Sensitivity Analysis\n\n${w.result_analysis || ""}`,
      ].join("\n\n")
    : [
        `## 摘要\n\n${w.abstract || ""}`,
        `## 一、问题重述与分析\n\n${w.problem_restatement || ""}`,
        `## 二、模型假设与符号说明\n\n${w.assumptions_section || ""}\n\n${w.notations_table || ""}`,
        `## 三、模型建立与求解\n\n${w.model_formulation || ""}`,
        `## 四、结果分析与讨论\n\n${w.result_analysis || ""}`,
      ].join("\n\n");

  const tableLines = (w.notations_table || "")
    .split("\n")
    .filter((l) => l.trim().startsWith("|"));
  const notationsTex = tableLines.length >= 2 ? mdTableToBooktabs(tableLines) : w.notations_table || "";

  const latex = isMcm
    ? `\\documentclass[12pt,letterpaper]{article}\n\\usepackage{amsmath,amssymb,booktabs,graphicx,geometry}\n\\geometry{left=1in,right=1in,top=1in,bottom=1in}\n\\title{${session.title}}\n\\begin{document}\n\\maketitle\n\\begin{abstract}\n${w.abstract || ""}\n\\end{abstract}\n\\section{Introduction and Problem Restatement}\n${w.problem_restatement || ""}\n\\section{Assumptions and Notations}\n${w.assumptions_section || ""}\n${notationsTex}\n\\section{Model Formulation and Solution}\n${w.model_formulation || ""}\n\\section{Results and Sensitivity Analysis}\n${w.result_analysis || ""}\n\\end{document}\n`
    : `\\documentclass[12pt,a4paper]{ctexart}\n\\usepackage{amsmath,amssymb,booktabs,graphicx,geometry}\n\\geometry{left=2.5cm,right=2.5cm,top=2.5cm,bottom=2.5cm}\n\\title{${session.title}}\n\\begin{document}\n\\maketitle\n\\begin{abstract}\n${w.abstract || ""}\n\\end{abstract}\n\\section{问题重述与分析}\n${w.problem_restatement || ""}\n\\section{模型假设与符号说明}\n${w.assumptions_section || ""}\n${notationsTex}\n\\section{模型建立与求解}\n${w.model_formulation || ""}\n\\section{结果分析与讨论}\n${w.result_analysis || ""}\n\\end{document}\n`;

  return { markdown, latex };
}
