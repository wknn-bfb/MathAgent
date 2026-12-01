"use client";

import React, { useEffect, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  BookMarked,
  Layers,
  Plus,
  RotateCcw,
  Save,
  StepForward,
  Trash2,
} from "lucide-react";
import type { ModelerOutput, RecommendedModel, Session } from "@/types/mathagent";

interface ModelerViewProps {
  session: Session;
  busy: boolean;
  demoMode?: boolean;
  onSaveOverride: (modelerOutput: ModelerOutput, modelerNote: string) => Promise<void>;
  onRerunModeler: (modelerNote: string) => Promise<void>;
  onContinueToCoder: (modelerOutput: ModelerOutput, coderNote: string) => Promise<void>;
}

function formatListField(val: string | string[] | undefined): string {
  if (Array.isArray(val)) return val.join("；");
  return val || "";
}

export default function ModelerView({
  session,
  busy,
  demoMode = false,
  onSaveOverride,
  onRerunModeler,
  onContinueToCoder,
}: ModelerViewProps) {
  const rawOutput = session.state?.modeler_result?.output;
  const [models, setModels] = useState<RecommendedModel[]>([]);
  const [assumptions, setAssumptions] = useState<string[]>([]);
  const [framework, setFramework] = useState("");
  const [modelerNote, setModelerNote] = useState("");
  const [coderNote, setCoderNote] = useState("");

  useEffect(() => {
    const out = session.state?.modeler_result?.output;
    setModels(
      Array.isArray(out?.recommended_models)
        ? out.recommended_models.map((m) => ({ ...m }))
        : [],
    );
    setAssumptions(Array.isArray(out?.assumptions) ? [...out.assumptions] : []);
    setFramework(out?.solution_framework || "");
    setModelerNote(session.state?.human_feedback?.modeler_note || "");
    setCoderNote(session.state?.human_feedback?.coder_note || "");
  }, [session.id, session.state?.modeler_result, session.state?.human_feedback]);

  if (!rawOutput) {
    return (
      <div className="mx-auto max-w-4xl rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center text-sm text-slate-500">
        尚未进入模型策略阶段。请先完成题目解析。
      </div>
    );
  }

  const buildEditedOutput = (): ModelerOutput => ({
    ...rawOutput,
    recommended_models: models.filter((m) => m.name.trim()),
    assumptions: assumptions.map((x) => x.trim()).filter(Boolean),
    solution_framework: framework,
  });

  const moveModel = (idx: number, delta: -1 | 1) => {
    const nextIdx = idx + delta;
    if (nextIdx < 0 || nextIdx >= models.length) return;
    setModels((prev) => {
      const copy = [...prev];
      const [item] = copy.splice(idx, 1);
      copy.splice(nextIdx, 0, item);
      return copy;
    });
  };

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-3.5 shadow-xs">
        <div>
          <h2 className="text-sm font-bold text-slate-900">阶段 2：模型选型策略与优秀论文检索</h2>
          <p className="text-xs text-slate-500">
            可调整推荐模型排序、删除或补充自定义方法，Coder 将严格依据修订后的策略编写代码
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={busy || demoMode}
            onClick={() => onSaveOverride(buildEditedOutput(), modelerNote)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <Save className="h-3.5 w-3.5" />
            保存修订
          </button>
          <button
            type="button"
            disabled={busy || demoMode}
            onClick={() => onRerunModeler(modelerNote)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-800 hover:bg-amber-100 disabled:opacity-50"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            重新检索建模
          </button>
          <button
            type="button"
            disabled={busy || demoMode}
            onClick={() => onContinueToCoder(buildEditedOutput(), coderNote)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            <StepForward className="h-3.5 w-3.5" />
            确认并执行代码求解
          </button>
        </div>
      </div>

      {/* Recommended Model Cards */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
            <Layers className="h-3.5 w-3.5 text-indigo-600" />
            推荐数学模型卡片 ({models.length})
          </h3>
          <button
            type="button"
            onClick={() =>
              setModels((prev) => [
                ...prev,
                { name: "新候选模型", suitable_for: "全题", reason: "", pros: "", cons: "" },
              ])
            }
            className="inline-flex items-center gap-1 rounded-md bg-indigo-50 px-2.5 py-1 text-xs font-medium text-indigo-700 hover:bg-indigo-100"
          >
            <Plus className="h-3.5 w-3.5" />
            添加自定义模型
          </button>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {models.map((m, idx) => (
            <div
              key={idx}
              className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs transition hover:border-indigo-200"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 flex-1 items-center gap-2">
                  <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-slate-900 text-[11px] font-bold text-white">
                    {idx + 1}
                  </span>
                  <input
                    type="text"
                    value={m.name}
                    onChange={(e) =>
                      setModels((prev) =>
                        prev.map((x, i) => (i === idx ? { ...x, name: e.target.value } : x)),
                      )
                    }
                    className="min-w-0 flex-1 rounded border border-transparent bg-transparent px-1.5 py-0.5 text-sm font-bold text-slate-900 hover:border-slate-200 focus:border-indigo-500 focus:bg-white focus:outline-none"
                  />
                </div>
                <div className="flex shrink-0 items-center gap-1">
                  <button
                    type="button"
                    disabled={idx === 0}
                    onClick={() => moveModel(idx, -1)}
                    className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700 disabled:opacity-30"
                  >
                    <ArrowUp className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    disabled={idx === models.length - 1}
                    onClick={() => moveModel(idx, 1)}
                    className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700 disabled:opacity-30"
                  >
                    <ArrowDown className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setModels((prev) => prev.filter((_, i) => i !== idx))}
                    className="rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>

              <div className="mt-2 flex flex-wrap gap-1.5">
                {(m.suitable_for || m.suitability) && (
                  <span className="rounded bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-700">
                    适用：{m.suitable_for || m.suitability}
                  </span>
                )}
                {m.reference_source && (
                  <span className="rounded bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700">
                    文献来源：{m.reference_source}
                  </span>
                )}
              </div>

              <textarea
                value={m.reason || m.rationale || ""}
                rows={3}
                placeholder="选型依据与数学适用性说明..."
                onChange={(e) =>
                  setModels((prev) =>
                    prev.map((x, i) => (i === idx ? { ...x, reason: e.target.value } : x)),
                  )
                }
                className="mt-2.5 w-full rounded-lg border border-slate-200 bg-slate-50/50 p-2 text-xs leading-relaxed focus:border-indigo-500 focus:bg-white focus:outline-none"
              />

              {(m.pros || m.cons) && (
                <div className="mt-2 grid grid-cols-2 gap-2 text-[11px] text-slate-600">
                  <div className="rounded bg-emerald-50/50 p-2">
                    <span className="font-semibold text-emerald-700">优点：</span>
                    {formatListField(m.pros)}
                  </div>
                  <div className="rounded bg-amber-50/50 p-2">
                    <span className="font-semibold text-amber-700">局限：</span>
                    {formatListField(m.cons)}
                  </div>
                </div>
              )}
            </div>
          ))}
        </div>
      </section>

      {/* Assumptions & Solution Framework */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              建模基本假设 ({assumptions.length})
            </h3>
            <button
              type="button"
              onClick={() => setAssumptions((prev) => [...prev, ""])}
              className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-200"
            >
              <Plus className="h-3.5 w-3.5" />
              新增假设
            </button>
          </div>
          <div className="space-y-2">
            {assumptions.map((a, idx) => (
              <div key={idx} className="flex items-center gap-2">
                <span className="text-xs font-semibold text-slate-400">{idx + 1}.</span>
                <input
                  type="text"
                  value={a}
                  onChange={(e) =>
                    setAssumptions((prev) => prev.map((x, i) => (i === idx ? e.target.value : x)))
                  }
                  className="flex-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setAssumptions((prev) => prev.filter((_, i) => i !== idx))}
                  className="rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
            总体求解流程框架
          </h3>
          <textarea
            value={framework}
            onChange={(e) => setFramework(e.target.value)}
            rows={5}
            className="w-full rounded-lg border border-slate-200 bg-slate-50/50 p-2.5 text-xs leading-relaxed focus:border-indigo-500 focus:bg-white focus:outline-none"
          />
          <div className="mt-3 flex flex-wrap items-center gap-1.5">
            <BookMarked className="h-3.5 w-3.5 text-slate-400" />
            <span className="text-[11px] font-medium text-slate-500">Hybrid RAG 论文来源：</span>
            {(rawOutput.rag_sources || []).length > 0 ? (
              rawOutput.rag_sources!.map((src) => (
                <span
                  key={src}
                  className="rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-700"
                >
                  {src}
                </span>
              ))
            ) : (
              <span className="text-[11px] text-slate-400">无</span>
            )}
          </div>
        </section>
      </div>

      {/* Guidance Inputs */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-700">
              Modeler 调整建议（重跑阶段 2 时生效）
            </label>
            <input
              type="text"
              value={modelerNote}
              onChange={(e) => setModelerNote(e.target.value)}
              placeholder="例如：对比整数规划与启发式遗传算法"
              className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-700">
              Coder 编程要求（推进至代码求解时生效）
            </label>
            <input
              type="text"
              value={coderNote}
              onChange={(e) => setCoderNote(e.target.value)}
              placeholder="例如：务必绘制灵敏度曲线和约束资源柱状图"
              className="w-full rounded-lg border border-slate-200 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>
        </div>
      </section>
    </div>
  );
}
