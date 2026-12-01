"use client";

import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Code2,
  Copy,
  Download,
  Image as ImageIcon,
  Loader2,
  Maximize2,
  Play,
  RotateCcw,
  StepForward,
  TerminalSquare,
  Undo2,
  X,
  XCircle,
} from "lucide-react";
import type { Session } from "@/types/mathagent";

interface CoderViewProps {
  session: Session;
  busy: boolean;
  demoMode?: boolean;
  onRerunSubquestions: (subIndices: number[], coderNote: string) => Promise<void>;
  onExecuteSandboxCode: (subQ: number, code: string) => Promise<void>;
  onContinueToWriter: (writerNote: string) => Promise<void>;
}

export default function CoderView({
  session,
  busy,
  demoMode = false,
  onRerunSubquestions,
  onExecuteSandboxCode,
  onContinueToWriter,
}: CoderViewProps) {
  const rawOutput = session.state?.coder_result?.output;
  const [viewModeMap, setViewModeMap] = useState<Record<number, "code" | "output">>({});
  const [draftCodeMap, setDraftCodeMap] = useState<Record<number, string>>({});
  const [executingSubQ, setExecutingSubQ] = useState<number | null>(null);
  const [copiedId, setCopiedId] = useState<number | null>(null);
  const [coderNote, setCoderNote] = useState("");
  const [writerNote, setWriterNote] = useState("");
  const [zoomedImg, setZoomedImg] = useState<string | null>(null);

  useEffect(() => {
    const subs = session.state?.coder_result?.output?.sub_results || [];
    const nextCodes: Record<number, string> = {};
    subs.forEach((s) => {
      nextCodes[s.sub_q] = s.code || "";
    });
    setDraftCodeMap(nextCodes);
    setCoderNote(session.state?.human_feedback?.coder_note || "");
    setWriterNote(session.state?.human_feedback?.writer_note || "");
  }, [session.id, session.state?.coder_result, session.state?.human_feedback]);

  if (!rawOutput) {
    return (
      <div className="mx-auto max-w-4xl rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-500">
        尚未进入代码求解阶段。请先完成题目解析与模型策略。
      </div>
    );
  }

  const subResults = rawOutput.sub_results || [];
  const plots =
    rawOutput.plots && rawOutput.plots.length > 0
      ? rawOutput.plots
      : rawOutput.image_base64
        ? [rawOutput.image_base64]
        : [];

  const copyCode = async (subQ: number, code: string) => {
    await navigator.clipboard.writeText(code);
    setCopiedId(subQ);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const runCustomCode = async (subQ: number) => {
    const code = draftCodeMap[subQ] ?? "";
    setExecutingSubQ(subQ);
    try {
      await onExecuteSandboxCode(subQ, code);
      setViewModeMap((p) => ({ ...p, [subQ]: "output" }));
    } finally {
      setExecutingSubQ(null);
    }
  };

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-3.5 shadow-xs">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-bold text-slate-900">阶段 3：Python 沙箱求解与约束验算</h2>
            {rawOutput.needs_review ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-0.5 text-[11px] font-medium text-amber-800">
                <AlertTriangle className="h-3 w-3" />
                部分小问需人工复核
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 text-[11px] font-medium text-emerald-800">
                <CheckCircle2 className="h-3 w-3" />
                程序验证通过
              </span>
            )}
          </div>
          <p className="mt-0.5 text-xs text-slate-500">
            {rawOutput.code_summary || "已汇总数值求解结果"} · 支持切换到「代码」直接修改并免 LLM 秒级原地重跑
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={busy || demoMode}
            onClick={() => onRerunSubquestions([], coderNote)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-800 hover:bg-amber-100 disabled:opacity-50"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            全部重跑求解
          </button>
          <button
            type="button"
            disabled={busy || demoMode}
            onClick={() => onContinueToWriter(writerNote)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <StepForward className="h-3.5 w-3.5" />
            确认并撰写论文终稿
          </button>
        </div>
      </div>

      {/* Numerical Analysis Summary */}
      {rawOutput.numerical_analysis && (
        <section className="rounded-xl border border-indigo-100 bg-indigo-50/40 p-4">
          <h3 className="mb-1 text-xs font-semibold uppercase tracking-wide text-indigo-700">
            跨小问数值关联推理
          </h3>
          <p className="text-xs leading-relaxed text-slate-700">{rawOutput.numerical_analysis}</p>
        </section>
      )}

      {/* Per-Subquestion Cards */}
      <section className="space-y-4">
        {subResults.map((sub) => {
          const mode = viewModeMap[sub.sub_q] || "output";
          const passed = sub.verified ?? sub.success;
          const draftCode = draftCodeMap[sub.sub_q] ?? sub.code ?? "";
          const isDirty = draftCode !== (sub.code || "");
          const isExecThis = executingSubQ === sub.sub_q;
          const checks = sub.constraint_checks || [];

          return (
            <div
              key={sub.sub_q}
              className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-3">
                <div className="flex min-w-0 flex-1 items-center gap-2.5">
                  <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-indigo-600 text-xs font-bold text-white">
                    {sub.sub_q}
                  </span>
                  <div className="min-w-0">
                    <div className="truncate text-xs font-semibold text-slate-900">
                      {sub.objective}
                    </div>
                    {sub.verification_note && (
                      <div className="mt-0.5 text-[11px] text-slate-500">
                        校验说明：{sub.verification_note}
                      </div>
                    )}
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                      passed ? "bg-emerald-50 text-emerald-700" : "bg-rose-50 text-rose-700"
                    }`}
                  >
                    {passed ? "✓ 校验通过" : "✗ 需复核"}
                  </span>

                  <div className="inline-flex rounded-md border border-slate-200 bg-white p-0.5 text-[11px]">
                    <button
                      type="button"
                      onClick={() => setViewModeMap((p) => ({ ...p, [sub.sub_q]: "output" }))}
                      className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-medium ${
                        mode === "output" ? "bg-slate-900 text-white" : "text-slate-600"
                      }`}
                    >
                      <TerminalSquare className="h-3 w-3" />
                      输出
                    </button>
                    <button
                      type="button"
                      onClick={() => setViewModeMap((p) => ({ ...p, [sub.sub_q]: "code" }))}
                      className={`inline-flex items-center gap-1 rounded px-2 py-0.5 font-medium ${
                        mode === "code" ? "bg-slate-900 text-white" : "text-slate-600"
                      }`}
                    >
                      <Code2 className="h-3 w-3" />
                      代码{isDirty ? " *" : ""}
                    </button>
                  </div>

                  <button
                    type="button"
                    disabled={busy || demoMode || isExecThis}
                    onClick={() => runCustomCode(sub.sub_q)}
                    title="直接在隔离沙箱执行上方代码（不调用 LLM）"
                    className="inline-flex items-center gap-1 rounded-md bg-emerald-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-emerald-700 disabled:opacity-50"
                  >
                    {isExecThis ? (
                      <Loader2 className="h-3 w-3 animate-spin" />
                    ) : (
                      <Play className="h-3 w-3 fill-current" />
                    )}
                    沙箱运行
                  </button>

                  <button
                    type="button"
                    disabled={busy || demoMode}
                    onClick={() => onRerunSubquestions([sub.sub_q], coderNote)}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                  >
                    <RotateCcw className="h-3 w-3" />
                    AI 重写
                  </button>
                </div>
              </div>

              {/* Constraint Verification Checklist */}
              {checks.length > 0 && (
                <div className="flex flex-wrap gap-1.5 border-b border-slate-100 bg-slate-50/40 px-4 py-2">
                  <span className="text-[11px] font-medium text-slate-500">约束验算：</span>
                  {checks.map((c, ci) => (
                    <span
                      key={ci}
                      className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] ${
                        c.passed
                          ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                          : "bg-rose-50 text-rose-700 ring-1 ring-rose-200"
                      }`}
                    >
                      {c.passed ? (
                        <CheckCircle2 className="h-3 w-3" />
                      ) : (
                        <XCircle className="h-3 w-3" />
                      )}
                      {c.label}
                    </span>
                  ))}
                </div>
              )}

              {mode === "code" ? (
                <div className="bg-slate-950 p-3">
                  <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
                    <span>可直接在下方微调 Python 求解/绘图脚本，点击右上角「沙箱运行」即时刷新结果</span>
                    <div className="flex items-center gap-2">
                      {isDirty && (
                        <button
                          type="button"
                          onClick={() =>
                            setDraftCodeMap((p) => ({ ...p, [sub.sub_q]: sub.code || "" }))
                          }
                          className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-slate-200 hover:bg-slate-700"
                        >
                          <Undo2 className="h-3 w-3" />
                          还原
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => copyCode(sub.sub_q, draftCode)}
                        className="inline-flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-slate-200 hover:bg-slate-700"
                      >
                        {copiedId === sub.sub_q ? (
                          <Check className="h-3 w-3 text-emerald-400" />
                        ) : (
                          <Copy className="h-3 w-3" />
                        )}
                        复制代码
                      </button>
                    </div>
                  </div>
                  <textarea
                    value={draftCode}
                    readOnly={demoMode}
                    spellCheck={false}
                    onChange={(e) =>
                      setDraftCodeMap((p) => ({ ...p, [sub.sub_q]: e.target.value }))
                    }
                    rows={14}
                    className="w-full resize-y rounded-lg border border-slate-800 bg-slate-900 p-3 font-mono text-xs leading-relaxed text-slate-100 focus:border-indigo-500 focus:outline-none"
                  />
                </div>
              ) : (
                <div className="space-y-2 p-4">
                  <pre className="max-h-72 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-900 p-3 font-mono text-xs leading-relaxed text-emerald-200">
                    {sub.output || "（无标准输出）"}
                  </pre>
                  {sub.stderr && (
                    <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-lg bg-rose-950 p-3 font-mono text-xs text-rose-200">
                      {sub.stderr}
                    </pre>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </section>

      {/* Plots Gallery */}
      {plots.length > 0 && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
            <ImageIcon className="h-4 w-4 text-indigo-600" />
            可视化计算图表 ({plots.length})
          </div>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {plots.map((b64, i) => {
              const src = b64.startsWith("data:") ? b64 : `data:image/png;base64,${b64}`;
              return (
                <div
                  key={i}
                  className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50"
                >
                  <div className="relative bg-white p-2">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={src}
                      alt={`计算结果图表 ${i + 1}`}
                      className="mx-auto max-h-72 w-auto cursor-pointer object-contain"
                      onClick={() => setZoomedImg(src)}
                    />
                  </div>
                  <div className="flex items-center justify-between border-t border-slate-200 px-3 py-2 text-xs text-slate-600">
                    <span>图 {i + 1}</span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setZoomedImg(src)}
                        className="inline-flex items-center gap-1 hover:text-indigo-600"
                      >
                        <Maximize2 className="h-3.5 w-3.5" />
                        放大
                      </button>
                      <a
                        href={src}
                        download={`mathagent_fig_${i + 1}.png`}
                        className="inline-flex items-center gap-1 hover:text-indigo-600"
                      >
                        <Download className="h-3.5 w-3.5" />
                        PNG
                      </a>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
          {rawOutput.plot_description && (
            <p className="mt-3 text-xs leading-relaxed text-slate-600">
              图表说明：{rawOutput.plot_description}
            </p>
          )}
        </section>
      )}

      {/* Human Guidance Inputs */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-700">
              AI 重写指导建议（点击「AI 重写」时生效）
            </label>
            <input
              type="text"
              value={coderNote}
              onChange={(e) => setCoderNote(e.target.value)}
              placeholder="例如：绘图字号调大并标注最优点坐标"
              className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-700">
              论文写作指导（推进至 Writer 时生效）
            </label>
            <input
              type="text"
              value={writerNote}
              onChange={(e) => setWriterNote(e.target.value)}
              placeholder="例如：摘要突出成本降幅百分比与鲁棒性结论"
              className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>
        </div>
      </section>

      {/* Lightbox Modal */}
      {zoomedImg && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/80 p-6"
          onClick={() => setZoomedImg(null)}
        >
          <button
            type="button"
            onClick={() => setZoomedImg(null)}
            className="absolute right-5 top-5 rounded-full bg-white/10 p-2 text-white hover:bg-white/20"
          >
            <X className="h-5 w-5" />
          </button>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={zoomedImg}
            alt="高清图表预览"
            className="max-h-[90vh] max-w-[92vw] rounded-lg bg-white p-2 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          />
        </div>
      )}
    </div>
  );
}
