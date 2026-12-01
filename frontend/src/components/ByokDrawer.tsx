"use client";

import React, { useState } from "react";
import {
  CheckCircle2,
  Eye,
  EyeOff,
  Globe,
  KeyRound,
  Loader2,
  RotateCcw,
  Sparkles,
  Trash2,
  X,
  AlertCircle,
} from "lucide-react";
import type { AgentName, ConfigTestResponse, LlmConfigState, ProviderType } from "@/types/mathagent";
import {
  PROVIDER_PRESETS,
  clearLlmConfig,
  createEmptyLlmConfig,
  isModelMultimodal,
  resolveUiAgentModel,
} from "@/lib/llmConfig";
import { testLlmConfig } from "@/lib/api";

interface ByokDrawerProps {
  open: boolean;
  config: LlmConfigState;
  onChange: (next: LlmConfigState) => void;
  onClose: () => void;
}

const AGENT_META: Array<{ id: AgentName; title: string; hint: string }> = [
  { id: "analyst", title: "Analyst（题目分析）", hint: "负责拆解小问、提取约束与赛题 RAG" },
  { id: "modeler", title: "Modeler（模型策略）", hint: "负责论文 RAG + 联网检索与模型推荐" },
  { id: "coder", title: "Coder（代码求解）", hint: "负责 ReAct 沙箱求解、自检与 matplotlib 绘图" },
  { id: "writer", title: "Writer（论文撰写）", hint: "推荐使用多模态模型（如 gpt-4o / qwen-vl-max）直读图表" },
];

export default function ByokDrawer({ open, config, onChange, onClose }: ByokDrawerProps) {
  const [showKeyMap, setShowKeyMap] = useState<Record<string, boolean>>({});
  const [testingKey, setTestingKey] = useState<string | null>(null);
  const [testResults, setTestResults] = useState<Record<string, ConfigTestResponse | { ok: false; message: string }>>({});
  const [showAgentOverrides, setShowAgentOverrides] = useState<boolean>(false);

  if (!open) return null;

  const toggleShowKey = (k: string) =>
    setShowKeyMap((prev) => ({ ...prev, [k]: !prev[k] }));

  const applyPreset = (presetId: string) => {
    const preset = PROVIDER_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    onChange({
      ...config,
      default: {
        ...config.default,
        provider: preset.provider,
        base_url: preset.base_url,
        model: preset.models[0] || config.default.model,
      },
    });
  };

  const runTest = async (agent: "default" | AgentName) => {
    setTestingKey(agent);
    try {
      const targetCfg =
        agent === "default"
          ? config.default
          : {
              provider: config.agents[agent]?.provider || config.default.provider,
              base_url: config.agents[agent]?.base_url || config.default.base_url,
              api_key: config.agents[agent]?.api_key || config.default.api_key,
              model: config.agents[agent]?.model || config.default.model,
            };

      const res = await testLlmConfig({
        agent: agent === "default" ? "analyst" : agent,
        provider: targetCfg.provider,
        base_url: targetCfg.base_url,
        api_key: targetCfg.api_key,
        model: targetCfg.model,
        tavily_api_key: config.tavily_api_key,
        verify_tavily: agent === "default" && Boolean(config.tavily_api_key.trim()),
      });
      setTestResults((prev) => ({ ...prev, [agent]: res }));
    } catch (err) {
      setTestResults((prev) => ({
        ...prev,
        [agent]: { ok: false, message: err instanceof Error ? err.message : "连接测试失败" },
      }));
    } finally {
      setTestingKey(null);
    }
  };

  const writerModel = resolveUiAgentModel(config, "writer");
  const writerMultimodal = isModelMultimodal(writerModel);

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-slate-900/40 backdrop-blur-[1px]">
      <div className="flex h-full w-full max-w-2xl flex-col bg-white shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-50 text-indigo-600">
              <KeyRound className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-slate-900">模型与 API 密钥配置（BYOK）</h2>
              <p className="text-xs text-slate-500">
                凭证仅保存在本地浏览器 localStorage，服务端 SQLite 永不落盘明文 Key
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
            title="关闭"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 space-y-6 overflow-y-auto px-6 py-5">
          {/* Provider Quick Presets */}
          <section>
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                快速填充服务商模板
              </span>
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ${
                  writerMultimodal
                    ? "bg-emerald-50 text-emerald-700"
                    : "bg-amber-50 text-amber-700"
                }`}
              >
                <Sparkles className="h-3.5 w-3.5" />
                Writer ({writerModel}): {writerMultimodal ? "支持多模态直读图表" : "纯文本模式"}
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              {PROVIDER_PRESETS.map((p) => {
                const active = config.default.base_url === p.base_url && p.base_url !== "";
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => applyPreset(p.id)}
                    title={p.hint}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                      active
                        ? "border-indigo-600 bg-indigo-50 text-indigo-700"
                        : "border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50"
                    }`}
                  >
                    {p.label}
                  </button>
                );
              })}
            </div>
          </section>

          {/* Default Endpoint */}
          <section className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
            <div className="mb-3 flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">默认全局模型端点</h3>
                <p className="text-xs text-slate-500">所有未单独覆盖的 Agent 将继承此配置</p>
              </div>
              <button
                type="button"
                disabled={testingKey === "default"}
                onClick={() => runTest("default")}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
              >
                {testingKey === "default" && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                测试默认连接
              </button>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">协议类型</label>
                <select
                  value={config.default.provider}
                  onChange={(e) =>
                    onChange({
                      ...config,
                      default: { ...config.default, provider: e.target.value as ProviderType },
                    })
                  }
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
                >
                  <option value="openai">OpenAI Compatible (/v1)</option>
                  <option value="anthropic">Anthropic Messages API</option>
                </select>
              </div>

              <div>
                <label className="mb-1 block text-xs font-medium text-slate-700">Model 名称</label>
                <input
                  type="text"
                  list="default-model-suggestions"
                  value={config.default.model}
                  onChange={(e) =>
                    onChange({
                      ...config,
                      default: { ...config.default, model: e.target.value },
                    })
                  }
                  placeholder="例如 deepseek-chat / gpt-4o"
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
                />
                <datalist id="default-model-suggestions">
                  {PROVIDER_PRESETS.flatMap((p) => p.models).map((m) => (
                    <option key={m} value={m} />
                  ))}
                </datalist>
              </div>

              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-medium text-slate-700">Base URL</label>
                <input
                  type="text"
                  value={config.default.base_url}
                  onChange={(e) =>
                    onChange({
                      ...config,
                      default: { ...config.default, base_url: e.target.value },
                    })
                  }
                  placeholder="https://api.deepseek.com/v1"
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs focus:border-indigo-500 focus:outline-none"
                />
              </div>

              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-medium text-slate-700">API Key</label>
                <div className="relative">
                  <input
                    type={showKeyMap["default"] ? "text" : "password"}
                    value={config.default.api_key}
                    onChange={(e) =>
                      onChange({
                        ...config,
                        default: { ...config.default, api_key: e.target.value },
                      })
                    }
                    placeholder="sk-..."
                    className="w-full rounded-lg border border-slate-300 bg-white py-2 pl-3 pr-10 font-mono text-xs focus:border-indigo-500 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => toggleShowKey("default")}
                    className="absolute right-2.5 top-2 text-slate-400 hover:text-slate-600"
                  >
                    {showKeyMap["default"] ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
              </div>
            </div>

            {testResults["default"] && (
              <div
                className={`mt-3 flex items-start gap-2 rounded-lg px-3 py-2 text-xs ${
                  testResults["default"].ok
                    ? "bg-emerald-50 text-emerald-800"
                    : "bg-rose-50 text-rose-800"
                }`}
              >
                {testResults["default"].ok ? (
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
                ) : (
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                )}
                <div>
                  <div className="font-medium">{testResults["default"].message}</div>
                  {"latency_ms" in testResults["default"] && testResults["default"].ok && (
                    <div className="mt-0.5 text-[11px] opacity-80">
                      延迟 {testResults["default"].latency_ms}ms ·{" "}
                      {testResults["default"].tavily?.message || ""}
                    </div>
                  )}
                </div>
              </div>
            )}
          </section>

          {/* Tavily Optional Key */}
          <section className="rounded-xl border border-slate-200 p-4">
            <div className="mb-2 flex items-center gap-2">
              <Globe className="h-4 w-4 text-sky-600" />
              <h3 className="text-sm font-semibold text-slate-900">Tavily 联网检索 Key（可选）</h3>
            </div>
            <p className="mb-2.5 text-xs text-slate-500">
              留空时 Modeler 将仅使用本地 10,810+ 论文块 ChromaDB + BM25 混合检索；填写后自动启用实时算法文献补充检索。
            </p>
            <div className="relative">
              <input
                type={showKeyMap["tavily"] ? "text" : "password"}
                value={config.tavily_api_key}
                onChange={(e) => onChange({ ...config, tavily_api_key: e.target.value })}
                placeholder="tvly-..."
                className="w-full rounded-lg border border-slate-300 bg-white py-2 pl-3 pr-10 font-mono text-xs focus:border-indigo-500 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => toggleShowKey("tavily")}
                className="absolute right-2.5 top-2 text-slate-400 hover:text-slate-600"
              >
                {showKeyMap["tavily"] ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
          </section>

          {/* Per-Agent Overrides */}
          <section className="rounded-xl border border-slate-200">
            <button
              type="button"
              onClick={() => setShowAgentOverrides((v) => !v)}
              className="flex w-full items-center justify-between px-4 py-3 text-left hover:bg-slate-50"
            >
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  分 Agent 独立模型覆盖（进阶混搭）
                </h3>
                <p className="text-xs text-slate-500">
                  例如：Analyst/Coder 用 deepseek-chat，Writer 单独指定 gpt-4o 或 qwen-vl-max 读取图表
                </p>
              </div>
              <span className="text-xs font-medium text-indigo-600">
                {showAgentOverrides ? "收起" : "展开配置"}
              </span>
            </button>

            {showAgentOverrides && (
              <div className="space-y-4 border-t border-slate-200 p-4">
                {AGENT_META.map((agent) => {
                  const ov = config.agents[agent.id] || {};
                  const enabled = Boolean(ov.enabled);
                  const tr = testResults[agent.id];
                  return (
                    <div
                      key={agent.id}
                      className={`rounded-lg border p-3 ${
                        enabled ? "border-indigo-200 bg-indigo-50/30" : "border-slate-200 bg-white"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <label className="flex cursor-pointer items-center gap-2">
                          <input
                            type="checkbox"
                            checked={enabled}
                            onChange={(e) =>
                              onChange({
                                ...config,
                                agents: {
                                  ...config.agents,
                                  [agent.id]: { ...ov, enabled: e.target.checked },
                                },
                              })
                            }
                            className="h-4 w-4 rounded border-slate-300 text-indigo-600"
                          />
                          <span className="text-xs font-semibold text-slate-900">{agent.title}</span>
                        </label>
                        {enabled && (
                          <button
                            type="button"
                            disabled={testingKey === agent.id}
                            onClick={() => runTest(agent.id)}
                            className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
                          >
                            {testingKey === agent.id && <Loader2 className="h-3 w-3 animate-spin" />}
                            测试此 Agent
                          </button>
                        )}
                      </div>
                      <p className="mt-1 text-[11px] text-slate-500">{agent.hint}</p>

                      {enabled && (
                        <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                          <select
                            value={ov.provider || config.default.provider}
                            onChange={(e) =>
                              onChange({
                                ...config,
                                agents: {
                                  ...config.agents,
                                  [agent.id]: { ...ov, provider: e.target.value as ProviderType },
                                },
                              })
                            }
                            className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                          >
                            <option value="openai">OpenAI Compatible</option>
                            <option value="anthropic">Anthropic</option>
                          </select>
                          <input
                            type="text"
                            value={ov.model || ""}
                            onChange={(e) =>
                              onChange({
                                ...config,
                                agents: {
                                  ...config.agents,
                                  [agent.id]: { ...ov, model: e.target.value },
                                },
                              })
                            }
                            placeholder={`继承默认 (${config.default.model})`}
                            className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                          />
                          <input
                            type="text"
                            value={ov.base_url || ""}
                            onChange={(e) =>
                              onChange({
                                ...config,
                                agents: {
                                  ...config.agents,
                                  [agent.id]: { ...ov, base_url: e.target.value },
                                },
                              })
                            }
                            placeholder={`Base URL（留空继承 ${config.default.base_url}）`}
                            className="rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-[11px] sm:col-span-2"
                          />
                          <input
                            type="password"
                            value={ov.api_key || ""}
                            onChange={(e) =>
                              onChange({
                                ...config,
                                agents: {
                                  ...config.agents,
                                  [agent.id]: { ...ov, api_key: e.target.value },
                                },
                              })
                            }
                            placeholder="API Key（留空继承默认 Key）"
                            className="rounded border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-[11px] sm:col-span-2"
                          />
                        </div>
                      )}

                      {tr && (
                        <div
                          className={`mt-2 rounded px-2.5 py-1.5 text-[11px] ${
                            tr.ok ? "bg-emerald-50 text-emerald-700" : "bg-rose-50 text-rose-700"
                          }`}
                        >
                          {tr.message}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between border-t border-slate-200 bg-slate-50 px-6 py-3.5">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => onChange(createEmptyLlmConfig())}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              重置默认端点
            </button>
            <button
              type="button"
              onClick={() => {
                setTestResults({});
                onChange(clearLlmConfig());
              }}
              className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-white px-3 py-1.5 text-xs font-medium text-rose-600 hover:bg-rose-50"
            >
              <Trash2 className="h-3.5 w-3.5" />
              清空本地 Key
            </button>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
          >
            完成并应用
          </button>
        </div>
      </div>
    </div>
  );
}
