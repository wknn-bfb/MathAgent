"use client";

import React, { useEffect, useState } from "react";
import { BookOpen, Plus, RotateCcw, Save, StepForward, Trash2 } from "lucide-react";
import type { AnalystOutput, KeyVariable, Session } from "@/types/mathagent";

interface AnalysisViewProps {
  session: Session;
  busy: boolean;
  demoMode?: boolean;
  onSaveOverride: (analystOutput: AnalystOutput, analystNote: string) => Promise<void>;
  onRerunAnalyst: (analystNote: string) => Promise<void>;
  onContinueToModeler: (analystOutput: AnalystOutput, modelerNote: string) => Promise<void>;
}

function normalizeVariables(vars: AnalystOutput["key_variables"]): string[] {
  if (!Array.isArray(vars)) return [];
  return vars.map((v) => {
    if (typeof v === "string") return v;
    const obj = v as KeyVariable;
    return [obj.symbol, obj.meaning, obj.unit ? `(${obj.unit})` : ""].filter(Boolean).join("：");
  });
}

export default function AnalysisView({
  session,
  busy,
  demoMode = false,
  onSaveOverride,
  onRerunAnalyst,
  onContinueToModeler,
}: AnalysisViewProps) {
  const rawOutput = session.state?.analyst_result?.output;
  const [background, setBackground] = useState("");
  const [objectives, setObjectives] = useState<string[]>([]);
  const [constraints, setConstraints] = useState<string[]>([]);
  const [variables, setVariables] = useState<string[]>([]);
  const [analystNote, setAnalystNote] = useState("");
  const [modelerNote, setModelerNote] = useState("");

  useEffect(() => {
    const out = session.state?.analyst_result?.output;
    setBackground(out?.background || "");
    setObjectives(Array.isArray(out?.objectives) ? [...out.objectives] : []);
    setConstraints(Array.isArray(out?.constraints) ? [...out.constraints] : []);
    setVariables(normalizeVariables(out?.key_variables));
    setAnalystNote(session.state?.human_feedback?.analyst_note || "");
    setModelerNote(session.state?.human_feedback?.modeler_note || "");
  }, [session.id, session.state?.analyst_result, session.state?.human_feedback]);

  if (!rawOutput) {
    return (
      <div className="mx-auto max-w-4xl rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-500">
        尚未运行题目解析阶段。请点击右上角 <strong>开始建模</strong>。
      </div>
    );
  }

  const buildEditedOutput = (): AnalystOutput => ({
    ...rawOutput,
    background,
    objectives: objectives.map((x) => x.trim()).filter(Boolean),
    constraints: constraints.map((x) => x.trim()).filter(Boolean),
    key_variables: variables.map((x) => x.trim()).filter(Boolean),
  });

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      {/* Header Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-3.5 shadow-xs">
        <div>
          <h2 className="text-sm font-bold text-slate-900">阶段 1：题目结构化解析与赛题 RAG</h2>
          <p className="text-xs text-slate-500">
            可直接增删改小问目标、约束条件与关键变量，确认后继续推进至模型构建
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={busy || demoMode}
            onClick={() => onSaveOverride(buildEditedOutput(), analystNote)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <Save className="h-3.5 w-3.5" />
            保存修订
          </button>
          <button
            type="button"
            disabled={busy || demoMode}
            onClick={() => onRerunAnalyst(analystNote)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-800 hover:bg-amber-100 disabled:opacity-50"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            按补充指导重分析
          </button>
          <button
            type="button"
            disabled={busy || demoMode}
            onClick={() => onContinueToModeler(buildEditedOutput(), modelerNote)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <StepForward className="h-3.5 w-3.5" />
            确认并生成模型策略
          </button>
        </div>
      </div>

      {/* Background */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <label className="mb-2 block text-xs font-semibold uppercase tracking-wide text-slate-500">
          问题背景综述
        </label>
        <textarea
          value={background}
          onChange={(e) => setBackground(e.target.value)}
          rows={3}
          className="w-full rounded-lg border border-slate-200 bg-slate-50/50 p-3 text-sm leading-relaxed focus:border-indigo-500 focus:bg-white focus:outline-none"
        />
      </section>

      {/* Objectives & Constraints side-by-side */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Subquestion Objectives */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              拆解小问目标 ({objectives.length})
            </h3>
            <button
              type="button"
              onClick={() => setObjectives((prev) => [...prev, ""])}
              className="inline-flex items-center gap-1 rounded-md bg-indigo-50 px-2 py-1 text-xs font-medium text-indigo-700 hover:bg-indigo-100"
            >
              <Plus className="h-3.5 w-3.5" />
              新增小问
            </button>
          </div>
          <div className="space-y-2">
            {objectives.map((obj, idx) => (
              <div key={idx} className="flex items-start gap-2">
                <span className="mt-2 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-indigo-100 text-[11px] font-bold text-indigo-700">
                  {idx + 1}
                </span>
                <textarea
                  value={obj}
                  rows={2}
                  onChange={(e) =>
                    setObjectives((prev) => prev.map((v, i) => (i === idx ? e.target.value : v)))
                  }
                  className="flex-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs leading-relaxed focus:border-indigo-500 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setObjectives((prev) => prev.filter((_, i) => i !== idx))}
                  className="mt-1.5 rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </section>

        {/* Constraints */}
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              识别约束条件 ({constraints.length})
            </h3>
            <button
              type="button"
              onClick={() => setConstraints((prev) => [...prev, ""])}
              className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-200"
            >
              <Plus className="h-3.5 w-3.5" />
              新增约束
            </button>
          </div>
          <div className="space-y-2">
            {constraints.map((c, idx) => (
              <div key={idx} className="flex items-center gap-2">
                <input
                  type="text"
                  value={c}
                  onChange={(e) =>
                    setConstraints((prev) => prev.map((v, i) => (i === idx ? e.target.value : v)))
                  }
                  className="flex-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setConstraints((prev) => prev.filter((_, i) => i !== idx))}
                  className="rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Key Variables */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            关键决策变量与参数 ({variables.length})
          </h3>
          <button
            type="button"
            onClick={() => setVariables((prev) => [...prev, ""])}
            className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-200"
          >
            <Plus className="h-3.5 w-3.5" />
            添加变量
          </button>
        </div>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {variables.map((v, idx) => (
            <div key={idx} className="flex items-center gap-2">
              <input
                type="text"
                value={v}
                onChange={(e) =>
                  setVariables((prev) => prev.map((x, i) => (i === idx ? e.target.value : x)))
                }
                className="flex-1 rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setVariables((prev) => prev.filter((_, i) => i !== idx))}
                className="rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      </section>

      {/* RAG Retrieved Cases & Human Notes */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
            <BookOpen className="h-3.5 w-3.5 text-indigo-600" />
            赛题 RAG 命中历史真题
          </div>
          <div className="flex flex-wrap gap-1.5">
            {(rawOutput.retrieved_cases || []).length > 0 ? (
              rawOutput.retrieved_cases!.map((src) => (
                <span
                  key={src}
                  className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs font-medium text-indigo-700"
                >
                  {src}
                </span>
              ))
            ) : (
              <span className="text-xs text-slate-400">暂无匹配真题来源</span>
            )}
          </div>
          {rawOutput.case_insights && (
            <p className="mt-2.5 text-xs leading-relaxed text-slate-600">{rawOutput.case_insights}</p>
          )}
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
            人工指导意见（Human-in-the-Loop）
          </h3>
          <div className="space-y-2.5">
            <div>
              <label className="mb-1 block text-[11px] font-medium text-slate-600">
                重分析指导（analyst_note）
              </label>
              <input
                type="text"
                value={analystNote}
                onChange={(e) => setAnalystNote(e.target.value)}
                placeholder="例如：忽略离散取整假设，补充灵敏度分析小问"
                className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-[11px] font-medium text-slate-600">
                给 Modeler 的建模偏好（modeler_note）
              </label>
              <input
                type="text"
                value={modelerNote}
                onChange={(e) => setModelerNote(e.target.value)}
                placeholder="例如：优先使用 SciPy MILP / 模拟退火，避免纯枚举"
                className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
