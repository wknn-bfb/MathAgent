"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  Check,
  Download,
  Eye,
  FileArchive,
  Loader2,
  PenLine,
  RotateCcw,
  Save,
} from "lucide-react";
import MarkdownRenderer from "@/components/MarkdownRenderer";
import { buildClientPaperExport } from "@/lib/demoData";
import type { Session, WriterOutput } from "@/types/mathagent";

interface WriterViewProps {
  session: Session;
  busy: boolean;
  demoMode?: boolean;
  onSaveManuscript: (sections: Partial<WriterOutput>) => Promise<void>;
  onRewritePaper: (writerNote: string) => Promise<void>;
  onExportBundle: () => Promise<{ filename: string; download_url: string }>;
}

type SectionKey =
  | "full"
  | "abstract"
  | "problem_restatement"
  | "assumptions_section"
  | "notations_table"
  | "model_formulation"
  | "result_analysis";

const SECTIONS: Array<{ key: SectionKey; label: string }> = [
  { key: "full", label: "全文联览" },
  { key: "abstract", label: "摘要" },
  { key: "problem_restatement", label: "一、问题重述与分析" },
  { key: "assumptions_section", label: "二、模型假设" },
  { key: "notations_table", label: "三、符号说明" },
  { key: "model_formulation", label: "四、模型建立与求解" },
  { key: "result_analysis", label: "五、结果分析" },
];

export default function WriterView({
  session,
  busy,
  demoMode = false,
  onSaveManuscript,
  onRewritePaper,
  onExportBundle,
}: WriterViewProps) {
  const rawOutput = session.state?.writer_result?.output;
  const coderOutput = session.state?.coder_result?.output;
  const [activeSection, setActiveSection] = useState<SectionKey>("full");
  const [draft, setDraft] = useState<WriterOutput>({});
  const [writerNote, setWriterNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [lastDownloadUrl, setLastDownloadUrl] = useState<string | null>(null);

  useEffect(() => {
    const out = session.state?.writer_result?.output;
    setDraft({
      abstract: out?.abstract || "",
      problem_restatement: out?.problem_restatement || "",
      assumptions_section: out?.assumptions_section || "",
      notations_table: out?.notations_table || "",
      model_formulation: out?.model_formulation || "",
      result_analysis: out?.result_analysis || "",
    });
    setWriterNote(session.state?.human_feedback?.writer_note || "");
    if (session.state?.last_export_filename) {
      setLastDownloadUrl(
        `/api/sessions/${encodeURIComponent(session.id)}/download/${encodeURIComponent(
          session.state.last_export_filename,
        )}`,
      );
    } else {
      setLastDownloadUrl(null);
    }
  }, [session.id, session.state?.writer_result, session.state?.human_feedback, session.state?.last_export_filename]);

  const fullMarkdown = useMemo(() => {
    return [
      `## 摘要\n\n${draft.abstract || ""}`,
      `## 一、问题重述与分析\n\n${draft.problem_restatement || ""}`,
      `## 二、模型假设\n\n${draft.assumptions_section || ""}`,
      `## 三、符号说明\n\n${draft.notations_table || ""}`,
      `## 四、模型建立与求解\n\n${draft.model_formulation || ""}`,
      `## 五、结果分析\n\n${draft.result_analysis || ""}`,
    ].join("\n\n---\n\n");
  }, [draft]);

  if (!rawOutput) {
    return (
      <div className="mx-auto max-w-4xl rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-500">
        尚未进入论文撰写阶段。请先完成代码求解阶段。
      </div>
    );
  }

  const plots =
    coderOutput?.plots && coderOutput.plots.length > 0
      ? coderOutput.plots
      : coderOutput?.image_base64
        ? [coderOutput.image_base64]
        : [];

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSaveManuscript(draft);
      setSavedNotice(true);
      setTimeout(() => setSavedNotice(false), 1800);
    } finally {
      setSaving(false);
    }
  };

  const triggerBlobDownload = (content: string, filename: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const handleExport = async () => {
    setExporting(true);
    try {
      if (demoMode) {
        const mergedSession: Session = {
          ...session,
          state: {
            ...session.state,
            writer_result: { ...(session.state?.writer_result || {}), output: draft },
          },
        };
        const { markdown, latex } = buildClientPaperExport(mergedSession);
        triggerBlobDownload(markdown, "paper.md", "text/markdown;charset=utf-8");
        triggerBlobDownload(latex, "paper.tex", "application/x-tex;charset=utf-8");
        return;
      }
      await onSaveManuscript(draft);
      const res = await onExportBundle();
      setLastDownloadUrl(res.download_url);
      const a = document.createElement("a");
      a.href = res.download_url;
      a.download = res.filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } finally {
      setExporting(false);
    }
  };

  const currentValue = activeSection === "full" ? fullMarkdown : draft[activeSection] || "";

  return (
    <div className="mx-auto flex max-w-7xl flex-col gap-4">
      {/* Top Action Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-3.5 shadow-xs">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-bold text-slate-900">
              阶段 4：{session.state?.contest_mode === "mcm" ? "MCM/ICM 英文" : "CUMCM 中文"}双栏编辑器与学术交付
            </h2>
            <span className="rounded bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-700">
              {rawOutput.mode === "vision" ? "多模态看图写作" : "数值文本写作"}
            </span>
            <span className="rounded bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700">
              booktabs 三线表
            </span>
          </div>
          <p className="mt-0.5 text-xs text-slate-500">
            {demoMode
              ? "静态演示模式下支持在线编辑即时预览，点击导出可直接下载 .md 与 .tex（完整 .docx + .zip 请用本地 Docker）"
              : "支持逐章修订 Markdown/LaTeX 公式并实时 KaTeX 渲染，保存后可一键导出 .md + .tex + .docx + figures 打包"}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!demoMode && (
            <button
              type="button"
              disabled={saving || busy}
              onClick={handleSave}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              {savedNotice ? (
                <Check className="h-3.5 w-3.5 text-emerald-600" />
              ) : (
                <Save className="h-3.5 w-3.5" />
              )}
              {savedNotice ? "已保存" : "保存文稿修改"}
            </button>
          )}

          <button
            type="button"
            disabled={exporting || busy}
            onClick={handleExport}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs hover:bg-emerald-700 disabled:opacity-50"
          >
            {exporting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <FileArchive className="h-3.5 w-3.5" />
            )}
            {demoMode ? "下载示例 .md + .tex" : "导出交付包 (.zip)"}
          </button>

          {lastDownloadUrl && (
            <a
              href={lastDownloadUrl}
              download
              className="inline-flex items-center gap-1 rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1.5 text-xs font-medium text-emerald-700 hover:bg-emerald-100"
            >
              <Download className="h-3.5 w-3.5" />
              重新下载
            </a>
          )}
        </div>
      </div>

      {/* Section Pills + Rewrite Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-1">
          {SECTIONS.map((s) => (
            <button
              key={s.key}
              type="button"
              onClick={() => setActiveSection(s.key)}
              className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                activeSection === s.key
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              {s.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <input
            type="text"
            value={writerNote}
            onChange={(e) => setWriterNote(e.target.value)}
            placeholder="审稿重写意见（如：精简摘要到300字内）"
            className="w-60 rounded-lg border border-slate-200 px-2.5 py-1 text-xs focus:border-indigo-500 focus:outline-none"
          />
          <button
            type="button"
            disabled={busy || demoMode}
            onClick={() => onRewritePaper(writerNote)}
            className="inline-flex items-center gap-1 rounded-lg border border-amber-300 bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-800 hover:bg-amber-100 disabled:opacity-50"
          >
            <RotateCcw className="h-3 w-3" />
            按意见重写
          </button>
        </div>
      </div>

      {/* Dual-Pane Editor / KaTeX Preview */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Left: Markdown + LaTeX Editor */}
        <div className="flex flex-col rounded-xl border border-slate-200 bg-white shadow-xs">
          <div className="flex items-center justify-between border-b border-slate-200 px-4 py-2.5 text-xs font-semibold text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <PenLine className="h-3.5 w-3.5 text-indigo-600" />
              {activeSection === "full"
                ? "全文只读源码（请点击上方具体章节进行编辑）"
                : `Markdown / LaTeX 编辑：${SECTIONS.find((x) => x.key === activeSection)?.label}`}
            </span>
            <span className="font-mono text-[11px] text-slate-400">{currentValue.length} chars</span>
          </div>
          <textarea
            value={currentValue}
            readOnly={activeSection === "full"}
            onChange={(e) => {
              if (activeSection === "full") return;
              const val = e.target.value;
              setDraft((prev) => ({ ...prev, [activeSection]: val }));
            }}
            className={`min-h-[540px] w-full flex-1 resize-y rounded-b-xl p-4 font-mono text-xs leading-relaxed focus:outline-none ${
              activeSection === "full" ? "bg-slate-50 text-slate-600" : "bg-white text-slate-900"
            }`}
          />
        </div>

        {/* Right: Rendered KaTeX + Figures Preview */}
        <div className="flex flex-col rounded-xl border border-slate-200 bg-white shadow-xs">
          <div className="flex items-center justify-between border-b border-slate-200 px-4 py-2.5 text-xs font-semibold text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <Eye className="h-3.5 w-3.5 text-emerald-600" />
              学术排版实时预览（KaTeX + GFM）
            </span>
          </div>
          <div className="max-h-[620px] flex-1 overflow-y-auto p-5">
            <MarkdownRenderer content={currentValue} />

            {(activeSection === "full" || activeSection === "result_analysis") && plots.length > 0 && (
              <div className="mt-6 border-t border-slate-200 pt-4">
                <h4 className="mb-3 text-xs font-bold text-slate-700">附录：计算结果图表</h4>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  {plots.map((b64, i) => {
                    const src = b64.startsWith("data:") ? b64 : `data:image/png;base64,${b64}`;
                    return (
                      <figure key={i} className="rounded-lg border border-slate-200 p-2 text-center">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={src}
                          alt={`图 ${i + 1}`}
                          className="mx-auto max-h-48 w-auto object-contain"
                        />
                        <figcaption className="mt-1 text-[11px] text-slate-500">图 {i + 1}</figcaption>
                      </figure>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
