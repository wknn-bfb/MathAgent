"use client";

import React, { useRef, useState } from "react";
import {
  Copy,
  Database,
  FileSpreadsheet,
  FileText,
  FolderPlus,
  Loader2,
  Plus,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import type { DemoItem, PresetItem, Session, SessionSummary } from "@/types/mathagent";

interface SidebarProps {
  demos: DemoItem[];
  presets: PresetItem[];
  sessions: SessionSummary[];
  currentSession: Session | null;
  uploading: boolean;
  demoMode?: boolean;
  onCreateBlank: () => void;
  onApplyDemo: (demoKey: string) => void;
  onApplyPreset: (presetId: string) => void;
  onSelectSession: (sessionId: string) => void;
  onCloneSession: (sessionId: string) => void;
  onDeleteSession: (sessionId: string) => void;
  onUploadFiles: (files: File[], appendPdfToProblem: boolean) => void;
}

const STATUS_DOT: Record<string, string> = {
  idle: "bg-slate-300",
  running: "bg-indigo-500 animate-pulse",
  paused: "bg-amber-500",
  cancelled: "bg-rose-400",
  completed: "bg-emerald-500",
  error: "bg-rose-600",
};

const STAGE_LABEL: Record<string, string> = {
  init: "待启动",
  analyst_done: "分析完成",
  modeler_done: "建模完成",
  coder_done: "求解完成",
  writer_done: "论文完成",
};

export default function Sidebar({
  demos,
  presets,
  sessions,
  currentSession,
  uploading,
  demoMode = false,
  onCreateBlank,
  onApplyDemo,
  onApplyPreset,
  onSelectSession,
  onCloneSession,
  onDeleteSession,
  onUploadFiles,
}: SidebarProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [appendPdf, setAppendPdf] = useState(true);
  const [edaExpanded, setEdaExpanded] = useState(true);

  const dataFiles = currentSession?.state?.data_files || [];
  const dataContext = currentSession?.state?.data_context || "";

  return (
    <aside className="flex h-full w-76 shrink-0 flex-col border-r border-slate-200 bg-white">
      {/* Brand + New Blank */}
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3.5">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-600 to-violet-600 text-sm font-bold text-white shadow-sm">
            M
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-slate-900">MathAgent</div>
            <div className="text-[10px] font-medium text-slate-400">CUMCM Studio v2.0</div>
          </div>
        </div>
        <button
          type="button"
          disabled={demoMode}
          title={demoMode ? "只读演示模式下不可新建空白运行会话" : "新建空白数学建模会话"}
          onClick={onCreateBlank}
          className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-medium text-white shadow-xs hover:bg-indigo-700 disabled:opacity-40"
        >
          <Plus className="h-3.5 w-3.5" />
          新会话
        </button>
      </div>

      <div className="flex-1 space-y-5 overflow-y-auto px-3 py-4">
        {/* Zero-Config Full Showcase Demos */}
        {demos.length > 0 && (
          <section>
            <div className="mb-2 flex items-center justify-between px-1">
              <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
                <Sparkles className="h-3.5 w-3.5" />
                零配置全流程 Demo
              </span>
              <span className="text-[10px] text-slate-400">免 Key 秒看</span>
            </div>
            <div className="space-y-1.5">
              {demos.map((d) => {
                const isSelectedDemo =
                  demoMode && currentSession?.preset_id === d.demo_key;
                return (
                  <button
                    key={d.demo_key}
                    type="button"
                    onClick={() => onApplyDemo(d.demo_key)}
                    className={`w-full rounded-lg border p-2.5 text-left transition ${
                      isSelectedDemo
                        ? "border-indigo-500 bg-indigo-50/80 shadow-xs"
                        : "border-indigo-100 bg-indigo-50/40 hover:border-indigo-300 hover:bg-indigo-50/70"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="truncate text-xs font-semibold text-slate-900">
                        {d.title.replace(/^【Demo · 国赛】|^\[Demo · MCM\]\s*/g, "")}
                      </span>
                      <span
                        className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                          d.contest_mode === "mcm"
                            ? "bg-sky-100 text-sky-800"
                            : "bg-indigo-100 text-indigo-800"
                        }`}
                      >
                        {d.contest_mode === "mcm" ? "MCM 英文" : "CUMCM 国赛"}
                      </span>
                    </div>
                    <p className="mt-1 line-clamp-2 text-[11px] text-slate-500">
                      {d.problem_preview}
                    </p>
                  </button>
                );
              })}
            </div>
          </section>
        )}

        {/* Built-in Presets */}
        {!demoMode && presets.length > 0 && (
          <section>
            <div className="mb-2 flex items-center gap-1.5 px-1 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              <Sparkles className="h-3.5 w-3.5 text-amber-500" />
              自填题干与样例模板
            </div>
            <div className="space-y-1.5">
              {presets.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => onApplyPreset(p.id)}
                  className="w-full rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-left transition hover:border-indigo-300 hover:bg-indigo-50/40"
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="truncate text-xs font-semibold text-slate-800">{p.title}</span>
                    <span className="shrink-0 rounded bg-white px-1.5 py-0.5 text-[10px] font-medium text-slate-500 ring-1 ring-slate-200">
                      {p.category}
                    </span>
                  </div>
                  <p className="mt-1 line-clamp-2 text-[11px] leading-relaxed text-slate-500">
                    {p.summary}
                  </p>
                </button>
              ))}
            </div>
          </section>
        )}

        {/* Attachments & EDA Preview */}
        <section className="rounded-xl border border-slate-200 bg-slate-50/60 p-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
              <Database className="h-3.5 w-3.5 text-indigo-600" />
              附件与数据探查
            </div>
            <button
              type="button"
              disabled={!currentSession || uploading || demoMode}
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
            >
              {uploading ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Upload className="h-3 w-3" />
              )}
              上传文件
            </button>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".pdf,.csv,.xlsx,.xls,.json,.mat,.txt"
              className="hidden"
              onChange={(e) => {
                const list = Array.from(e.target.files || []);
                if (list.length > 0) onUploadFiles(list, appendPdf);
                e.target.value = "";
              }}
            />
          </div>

          <label className="mt-2 flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-600">
            <input
              type="checkbox"
              checked={appendPdf}
              onChange={(e) => setAppendPdf(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600"
            />
            PDF 题面自动追加到题干区
          </label>

          {dataFiles.length > 0 ? (
            <div className="mt-2.5 space-y-1">
              {dataFiles.map((fp) => {
                const name = fp.split(/[\\/]/).pop() || fp;
                return (
                  <div
                    key={fp}
                    className="flex items-center gap-1.5 rounded bg-white px-2 py-1 text-[11px] text-slate-700 ring-1 ring-slate-200"
                  >
                    <FileSpreadsheet className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
                    <span className="truncate font-mono">{name}</span>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="mt-2 rounded border border-dashed border-slate-200 px-2.5 py-2 text-center text-[11px] text-slate-400">
              支持 PDF 赛题与 CSV/XLSX/MAT/JSON 数据
            </div>
          )}

          {dataContext && (
            <div className="mt-2.5">
              <button
                type="button"
                onClick={() => setEdaExpanded((v) => !v)}
                className="flex w-full items-center justify-between text-[11px] font-medium text-indigo-600"
              >
                <span>数据 EDA 摘要</span>
                <span>{edaExpanded ? "收起" : "展开"}</span>
              </button>
              {edaExpanded && (
                <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap rounded-md bg-slate-900 p-2 font-mono text-[10px] leading-relaxed text-slate-200">
                  {dataContext}
                </pre>
              )}
            </div>
          )}
        </section>

        {/* Session History */}
        <section>
          <div className="mb-2 flex items-center justify-between px-1">
            <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              <FolderPlus className="h-3.5 w-3.5" />
              历史会话与对比 ({sessions.length})
            </span>
          </div>

          <div className="space-y-1.5">
            {sessions.map((s) => {
              const active = currentSession?.id === s.id;
              return (
                <div
                  key={s.id}
                  onClick={() => onSelectSession(s.id)}
                  className={`group cursor-pointer rounded-lg border p-2.5 transition ${
                    active
                      ? "border-indigo-500 bg-indigo-50/60 shadow-xs"
                      : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-1.5">
                      <span
                        className={`h-2 w-2 shrink-0 rounded-full ${
                          STATUS_DOT[s.status] || "bg-slate-300"
                        }`}
                      />
                      <span className="truncate text-xs font-semibold text-slate-800">{s.title}</span>
                    </div>
                    {!demoMode && (
                      <div
                        className="flex shrink-0 items-center gap-1 opacity-0 transition group-hover:opacity-100"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <button
                          type="button"
                          onClick={() => onCloneSession(s.id)}
                          title="克隆此会话用于多方案对比"
                          className="rounded p-1 text-slate-400 hover:bg-white hover:text-indigo-600"
                        >
                          <Copy className="h-3 w-3" />
                        </button>
                        <button
                          type="button"
                          onClick={() => onDeleteSession(s.id)}
                          title="删除会话"
                          className="rounded p-1 text-slate-400 hover:bg-white hover:text-rose-600"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    )}
                  </div>

                  <div className="mt-1.5 flex items-center justify-between text-[10px] text-slate-500">
                    <span>{STAGE_LABEL[s.current_stage] || s.current_stage}</span>
                    <span>
                      {s.metrics?.total_tokens ? `${s.metrics.total_tokens.toLocaleString()} tok` : "—"}
                    </span>
                  </div>

                  {s.models && s.models.length > 0 && (
                    <div className="mt-1.5 flex flex-wrap gap-1">
                      {s.models.slice(0, 2).map((m) => (
                        <span
                          key={m}
                          className="inline-flex items-center gap-0.5 rounded bg-slate-100 px-1.5 py-0.5 text-[10px] text-slate-600"
                        >
                          <FileText className="h-2.5 w-2.5" />
                          {m}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      </div>
    </aside>
  );
}
