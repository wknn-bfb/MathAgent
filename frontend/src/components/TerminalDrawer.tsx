"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { Check, Copy, Eraser, Terminal, X } from "lucide-react";
import type { AgentName, PipelineMetrics } from "@/types/mathagent";

interface TerminalDrawerProps {
  open: boolean;
  logs: string[];
  metrics?: PipelineMetrics;
  onClose: () => void;
  onClearView: () => void;
}

const STAGE_FILTERS = [
  { id: "all", label: "全部" },
  { id: "Analyst", label: "Analyst" },
  { id: "Modeler", label: "Modeler" },
  { id: "Coder", label: "Coder" },
  { id: "Writer", label: "Writer" },
];

const AGENT_ORDER: AgentName[] = ["analyst", "modeler", "coder", "writer"];

export default function TerminalDrawer({
  open,
  logs,
  metrics,
  onClose,
  onClearView,
}: TerminalDrawerProps) {
  const [filter, setFilter] = useState("all");
  const [copied, setCopied] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  const filteredLogs = useMemo(() => {
    if (filter === "all") return logs;
    return logs.filter((line) => line.includes(`[${filter}]`));
  }, [logs, filter]);

  useEffect(() => {
    if (open) {
      bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [filteredLogs.length, open]);

  if (!open) return null;

  const copyAll = async () => {
    await navigator.clipboard.writeText(filteredLogs.join("\n"));
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const stages = metrics?.stages || {};

  return (
    <div className="flex h-64 shrink-0 flex-col border-t border-slate-800 bg-slate-950 text-slate-100">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-2">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <Terminal className="h-3.5 w-3.5 text-emerald-400" />
            实时活动终端
            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
              {filteredLogs.length} 行
            </span>
          </div>
          <div className="flex items-center gap-1">
            {STAGE_FILTERS.map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setFilter(f.id)}
                className={`rounded px-2 py-0.5 text-[11px] transition ${
                  filter === f.id
                    ? "bg-indigo-600 text-white"
                    : "text-slate-400 hover:bg-slate-800 hover:text-slate-200"
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        {/* Per-Stage Metrics Strip */}
        <div className="hidden items-center gap-2 text-[10px] text-slate-400 lg:flex">
          {AGENT_ORDER.map((a) => {
            const st = stages[a];
            if (!st) return null;
            return (
              <span key={a} className="rounded bg-slate-900 px-2 py-0.5 ring-1 ring-slate-800">
                {a}: {(st.elapsed_ms / 1000).toFixed(1)}s · {st.total_tokens} tok
              </span>
            );
          })}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={copyAll}
            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
          >
            {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
            复制
          </button>
          <button
            type="button"
            onClick={onClearView}
            className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
          >
            <Eraser className="h-3 w-3" />
            清屏
          </button>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Log Stream */}
      <div className="flex-1 overflow-y-auto px-4 py-2.5 font-mono text-[11px] leading-relaxed">
        {filteredLogs.length === 0 ? (
          <div className="text-slate-500">暂无匹配日志，点击“开始建模”后将实时流式输出...</div>
        ) : (
          filteredLogs.map((line, i) => {
            const isErr = line.includes("❌") || line.includes("⚠️") || line.includes("失败");
            const isDone = line.includes("✅") || line.includes("完成");
            return (
              <div
                key={`${i}-${line.slice(0, 16)}`}
                className={
                  isErr
                    ? "text-amber-300"
                    : isDone
                      ? "text-emerald-300"
                      : "text-slate-300"
                }
              >
                {line}
              </div>
            );
          })
        )}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}
