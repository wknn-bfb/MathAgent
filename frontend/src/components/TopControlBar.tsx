"use client";

import React from "react";
import {
  Activity,
  CheckCircle2,
  Clock,
  Cpu,
  KeyRound,
  Loader2,
  PauseCircle,
  Play,
  RotateCcw,
  Square,
  StepForward,
  Terminal,
} from "lucide-react";
import type {
  ContestMode,
  ExecutionMode,
  LlmConfigState,
  PipelineStage,
  Session,
} from "@/types/mathagent";
import { isModelMultimodal, resolveUiAgentModel } from "@/lib/llmConfig";

export type WorkspaceTab = "problem" | "analyst" | "modeler" | "coder" | "writer";

interface TopControlBarProps {
  session: Session | null;
  activeTab: WorkspaceTab;
  executionMode: ExecutionMode;
  contestMode: ContestMode;
  llmConfig: LlmConfigState;
  terminalOpen: boolean;
  cancelling?: boolean;
  demoMode?: boolean;
  onSelectTab: (tab: WorkspaceTab) => void;
  onChangeMode: (mode: ExecutionMode) => void;
  onChangeContestMode: (mode: ContestMode) => void;
  onRunAll: () => void;
  onResumeNext: () => void;
  onCancel: () => void;
  onOpenByok: () => void;
  onToggleTerminal: () => void;
}

const STEPS: Array<{
  tab: WorkspaceTab;
  label: string;
  doneAt: PipelineStage[];
}> = [
  {
    tab: "analyst",
    label: "1. 题目解析",
    doneAt: ["analyst_done", "modeler_done", "coder_done", "writer_done"],
  },
  {
    tab: "modeler",
    label: "2. 模型构建",
    doneAt: ["modeler_done", "coder_done", "writer_done"],
  },
  {
    tab: "coder",
    label: "3. 代码求解",
    doneAt: ["coder_done", "writer_done"],
  },
  {
    tab: "writer",
    label: "4. 论文撰写",
    doneAt: ["writer_done"],
  },
];

export default function TopControlBar({
  session,
  activeTab,
  executionMode,
  contestMode,
  llmConfig,
  terminalOpen,
  cancelling = false,
  demoMode = false,
  onSelectTab,
  onChangeMode,
  onChangeContestMode,
  onRunAll,
  onResumeNext,
  onCancel,
  onOpenByok,
  onToggleTerminal,
}: TopControlBarProps) {
  const status = session?.status || "idle";
  const stage = session?.current_stage || "init";
  const metrics = session?.metrics || session?.state?.metrics || {};
  const isRunning = status === "running";
  const isPaused = status === "paused";

  const hasApiKey = Boolean(
    llmConfig.default.api_key.trim() ||
      Object.values(llmConfig.agents).some((a) => a?.enabled && a.api_key?.trim()),
  );
  const writerModel = resolveUiAgentModel(llmConfig, "writer");
  const writerVision = isModelMultimodal(writerModel);

  const elapsedSec = metrics.total_elapsed_ms
    ? (metrics.total_elapsed_ms / 1000).toFixed(1) + "s"
    : "0.0s";
  const tokensText = metrics.total_tokens
    ? `${metrics.total_tokens.toLocaleString()} tok`
    : "0 tok";

  return (
    <header className="border-b border-slate-200 bg-white px-5 py-3">
      {/* Row 1: Title + Execution Controls + BYOK Pill */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3">
          <h1 className="truncate text-base font-bold text-slate-900">
            {session ? session.title : "请选择或创建建模会话"}
          </h1>
          {session && (
            <span
              className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                status === "running"
                  ? "bg-indigo-50 text-indigo-700"
                  : status === "paused"
                    ? "bg-amber-50 text-amber-700"
                    : status === "completed"
                      ? "bg-emerald-50 text-emerald-700"
                      : status === "error" || status === "cancelled"
                        ? "bg-rose-50 text-rose-700"
                        : "bg-slate-100 text-slate-600"
              }`}
            >
              {status === "running"
                ? "执行中"
                : status === "paused"
                  ? "等待人工确认"
                  : status === "completed"
                    ? "已完成"
                    : status === "cancelled"
                      ? "已中止"
                      : status === "error"
                        ? "异常"
                        : "就绪"}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Contest Template Switch: CUMCM vs MCM/ICM */}
          <div
            title="选择论文写作与 LaTeX 导出模板语言"
            className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs"
          >
            <button
              type="button"
              disabled={isRunning || demoMode}
              onClick={() => onChangeContestMode("cumcm")}
              className={`rounded-md px-2 py-1 font-medium transition ${
                contestMode === "cumcm"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-500 hover:text-slate-800"
              }`}
            >
              国赛 CUMCM
            </button>
            <button
              type="button"
              disabled={isRunning || demoMode}
              onClick={() => onChangeContestMode("mcm")}
              className={`rounded-md px-2 py-1 font-medium transition ${
                contestMode === "mcm"
                  ? "bg-white text-sky-700 shadow-xs"
                  : "text-slate-500 hover:text-slate-800"
              }`}
            >
              美赛 MCM
            </button>
          </div>

          {/* Auto vs Step-by-Step Switch */}
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
            <button
              type="button"
              disabled={isRunning || demoMode}
              onClick={() => onChangeMode("auto")}
              className={`rounded-md px-2.5 py-1 font-medium transition ${
                executionMode === "auto"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-500 hover:text-slate-800"
              }`}
            >
              Auto 全自动
            </button>
            <button
              type="button"
              disabled={isRunning || demoMode}
              onClick={() => onChangeMode("step_by_step")}
              className={`rounded-md px-2.5 py-1 font-medium transition ${
                executionMode === "step_by_step"
                  ? "bg-white text-indigo-700 shadow-xs"
                  : "text-slate-500 hover:text-slate-800"
              }`}
            >
              逐步审阅
            </button>
          </div>

          {/* Primary Action Buttons */}
          {demoMode ? (
            <span className="rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-700">
              只读在线 Demo
            </span>
          ) : isRunning ? (
            <button
              type="button"
              disabled={cancelling}
              onClick={onCancel}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs hover:bg-rose-700 disabled:cursor-wait disabled:opacity-75"
            >
              {cancelling ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Square className="h-3.5 w-3.5 fill-current" />
              )}
              {cancelling ? "正在中止..." : "安全中止"}
            </button>
          ) : isPaused && stage !== "writer_done" ? (
            <>
              <button
                type="button"
                onClick={onResumeNext}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs hover:bg-indigo-700"
              >
                <StepForward className="h-3.5 w-3.5" />
                继续下一阶段
              </button>
              <button
                type="button"
                onClick={onRunAll}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                从头重跑
              </button>
            </>
          ) : (
            <button
              type="button"
              disabled={!session}
              onClick={onRunAll}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs hover:bg-indigo-700 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              {stage === "writer_done" ? "重新建模" : "开始建模"}
            </button>
          )}

          {/* Live Metrics */}
          <div className="hidden items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] text-slate-600 xl:flex">
            <span className="inline-flex items-center gap-1">
              <Clock className="h-3 w-3 text-slate-400" />
              {elapsedSec}
            </span>
            <span className="text-slate-300">|</span>
            <span className="inline-flex items-center gap-1">
              <Cpu className="h-3 w-3 text-slate-400" />
              {tokensText}
            </span>
          </div>

          {/* Terminal Drawer Toggle */}
          <button
            type="button"
            onClick={onToggleTerminal}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              terminalOpen
                ? "border-slate-800 bg-slate-900 text-white"
                : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
            }`}
          >
            <Terminal className="h-3.5 w-3.5" />
            日志终端
          </button>

          {/* BYOK Config Pill */}
          <button
            type="button"
            onClick={onOpenByok}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              hasApiKey
                ? "border-emerald-200 bg-emerald-50 text-emerald-800 hover:bg-emerald-100"
                : "border-amber-300 bg-amber-50 text-amber-800 hover:bg-amber-100"
            }`}
          >
            <KeyRound className="h-3.5 w-3.5" />
            <span>
              {hasApiKey
                ? `${llmConfig.default.model || "已配置"}${writerVision ? " · 视觉" : ""}`
                : "配置 API Key"}
            </span>
          </button>
        </div>
      </div>

      {/* Row 2: 5-Tab Navigation Stepper */}
      <div className="mt-3 flex items-center gap-1.5 overflow-x-auto">
        <button
          type="button"
          onClick={() => onSelectTab("problem")}
          className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
            activeTab === "problem"
              ? "bg-slate-900 text-white"
              : "bg-slate-100 text-slate-600 hover:bg-slate-200"
          }`}
        >
          0. 题目与数据输入
        </button>

        {STEPS.map((s) => {
          const isDone = s.doneAt.includes(stage);
          const isActiveTab = activeTab === s.tab;
          const isPausedHere =
            isPaused &&
            ((stage === "analyst_done" && s.tab === "analyst") ||
              (stage === "modeler_done" && s.tab === "modeler") ||
              (stage === "coder_done" && s.tab === "coder"));

          return (
            <button
              key={s.tab}
              type="button"
              onClick={() => onSelectTab(s.tab)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                isActiveTab
                  ? "bg-indigo-600 text-white shadow-xs"
                  : isDone
                    ? "bg-emerald-50 text-emerald-700 hover:bg-emerald-100"
                    : "bg-slate-100 text-slate-500 hover:bg-slate-200"
              }`}
            >
              {isDone ? (
                <CheckCircle2 className="h-3.5 w-3.5" />
              ) : isPausedHere ? (
                <PauseCircle className="h-3.5 w-3.5 text-amber-500" />
              ) : (
                <Activity className="h-3.5 w-3.5 opacity-60" />
              )}
              {s.label}
            </button>
          );
        })}
      </div>
    </header>
  );
}
