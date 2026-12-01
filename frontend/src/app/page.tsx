"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, FileText, Sparkles } from "lucide-react";
import ByokDrawer from "@/components/ByokDrawer";
import Sidebar from "@/components/Sidebar";
import TopControlBar, { type WorkspaceTab } from "@/components/TopControlBar";
import {
  cancelPipeline,
  cloneSession,
  createSession,
  createSessionFromPreset,
  deleteSession,
  fetchPresets,
  fetchSession,
  fetchSessions,
  resolveSseUrl,
  resumePipeline,
  startRunPipeline,
  updateSession,
  uploadSessionFiles,
} from "@/lib/api";
import {
  buildBackendLlmPayload,
  createEmptyLlmConfig,
  loadLlmConfig,
  saveLlmConfig,
} from "@/lib/llmConfig";
import type {
  ExecutionMode,
  LlmConfigState,
  PresetItem,
  Session,
  SessionSummary,
} from "@/types/mathagent";

export default function HomePage() {
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [currentSession, setCurrentSession] = useState<Session | null>(null);
  const [problemDraft, setProblemDraft] = useState("");
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("problem");
  const [executionMode, setExecutionMode] = useState<ExecutionMode>("auto");
  const [llmConfig, setLlmConfig] = useState<LlmConfigState>(createEmptyLlmConfig);
  const [byokOpen, setByokOpen] = useState(false);
  const [terminalOpen, setTerminalOpen] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const eventSourceRef = useRef<EventSource | null>(null);

  // Load saved BYOK config from localStorage once on mount
  useEffect(() => {
    setLlmConfig(loadLlmConfig());
  }, []);

  const handleLlmConfigChange = useCallback((next: LlmConfigState) => {
    setLlmConfig(next);
    saveLlmConfig(next);
  }, []);

  const refreshSessionsList = useCallback(async () => {
    const list = await fetchSessions();
    setSessions(list);
    return list;
  }, []);

  const openSession = useCallback(async (sessionId: string) => {
    const { session } = await fetchSession(sessionId);
    setCurrentSession(session);
    setProblemDraft(session.problem_text || "");
    setExecutionMode(session.execution_mode || "auto");
  }, []);

  // Initial load: presets + sessions (or create a default lp_production session if empty)
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [presetList, sessionList] = await Promise.all([fetchPresets(), fetchSessions()]);
        if (cancelled) return;
        setPresets(presetList);
        setSessions(sessionList);
        if (sessionList.length > 0) {
          await openSession(sessionList[0].id);
        } else if (presetList.length > 0) {
          const created = await createSessionFromPreset(presetList[0].id);
          if (cancelled) return;
          setCurrentSession(created);
          setProblemDraft(created.problem_text || "");
          await refreshSessionsList();
        }
      } catch (err) {
        if (!cancelled) {
          setErrorBanner(
            err instanceof Error
              ? `无法连接后端服务（请确认 FastAPI 8000 端口已启动）：${err.message}`
              : "初始化失败",
          );
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [openSession, refreshSessionsList]);

  // SSE subscription while a session run is active
  const attachSse = useCallback(
    (sessionId: string) => {
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
        eventSourceRef.current = null;
      }

      const es = new EventSource(resolveSseUrl(sessionId));
      eventSourceRef.current = es;

      es.addEventListener("log", (ev) => {
        try {
          const data = JSON.parse((ev as MessageEvent).data);
          if (!data.line) return;
          setCurrentSession((prev) =>
            prev && prev.id === sessionId
              ? { ...prev, logs: [...(prev.logs || []), data.line].slice(-500) }
              : prev,
          );
        } catch {
          // ignore malformed SSE log line
        }
      });

      const handleStatePayload = (raw: string, nextStatus?: string) => {
        try {
          const data = JSON.parse(raw);
          setCurrentSession((prev) => {
            if (!prev || prev.id !== sessionId) return prev;
            const st = data.state || prev.state;
            return {
              ...prev,
              state: st,
              status: nextStatus || data.status || st.status || prev.status,
              current_stage: data.current_stage || st.current_stage || prev.current_stage,
              metrics: data.metrics || st.metrics || prev.metrics,
            };
          });
        } catch {
          // ignore
        }
      };

      es.addEventListener("state", (ev) => handleStatePayload((ev as MessageEvent).data));
      es.addEventListener("paused", (ev) => {
        handleStatePayload((ev as MessageEvent).data, "paused");
        refreshSessionsList();
      });
      es.addEventListener("cancelled", (ev) => {
        handleStatePayload((ev as MessageEvent).data, "cancelled");
        refreshSessionsList();
      });
      es.addEventListener("error", (ev) => {
        const raw = (ev as MessageEvent).data;
        if (raw) {
          try {
            const data = JSON.parse(raw);
            if (data.message) setErrorBanner(data.message);
          } catch {
            // network close triggers native error event without data
          }
        }
      });
      es.addEventListener("done", () => {
        es.close();
        eventSourceRef.current = null;
        openSession(sessionId).catch(() => {});
        refreshSessionsList().catch(() => {});
      });
    },
    [openSession, refreshSessionsList],
  );

  useEffect(() => {
    return () => {
      eventSourceRef.current?.close();
    };
  }, []);

  const handleCreateBlank = async () => {
    setErrorBanner(null);
    const created = await createSession({ title: "新数学建模会话", execution_mode: executionMode });
    setCurrentSession(created);
    setProblemDraft("");
    setActiveTab("problem");
    await refreshSessionsList();
  };

  const handleApplyPreset = async (presetId: string) => {
    setErrorBanner(null);
    const created = await createSessionFromPreset(presetId);
    setCurrentSession(created);
    setProblemDraft(created.problem_text || "");
    setActiveTab("problem");
    await refreshSessionsList();
  };

  const handleCloneSession = async (sessionId: string) => {
    const cloned = await cloneSession(sessionId);
    setCurrentSession(cloned);
    setProblemDraft(cloned.problem_text || "");
    await refreshSessionsList();
  };

  const handleDeleteSession = async (sessionId: string) => {
    await deleteSession(sessionId);
    const list = await refreshSessionsList();
    if (currentSession?.id === sessionId) {
      if (list.length > 0) {
        await openSession(list[0].id);
      } else {
        setCurrentSession(null);
        setProblemDraft("");
      }
    }
  };

  const handleUploadFiles = async (files: File[], appendPdfToProblem: boolean) => {
    if (!currentSession) return;
    setUploading(true);
    setErrorBanner(null);
    try {
      const res = await uploadSessionFiles(currentSession.id, files, appendPdfToProblem);
      setCurrentSession(res.session);
      setProblemDraft(res.session.problem_text || "");
      await refreshSessionsList();
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "上传失败");
    } finally {
      setUploading(false);
    }
  };

  const saveProblemDraftIfNeeded = async () => {
    if (!currentSession) return;
    if (problemDraft !== currentSession.problem_text) {
      const updated = await updateSession(currentSession.id, {
        problem_text: problemDraft,
        execution_mode: executionMode,
      });
      setCurrentSession(updated);
    }
  };

  const handleRunAll = async () => {
    if (!currentSession) return;
    setErrorBanner(null);
    try {
      await saveProblemDraftIfNeeded();
      setTerminalOpen(true);
      await startRunPipeline(currentSession.id, {
        problem_text: problemDraft,
        execution_mode: executionMode,
        llm_config: buildBackendLlmPayload(llmConfig),
      });
      setCurrentSession((prev) => (prev ? { ...prev, status: "running", logs: [] } : prev));
      attachSse(currentSession.id);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "启动失败");
    }
  };

  const handleResumeNext = async () => {
    if (!currentSession) return;
    setErrorBanner(null);
    try {
      setTerminalOpen(true);
      await resumePipeline(currentSession.id, {
        target_stage: "auto_next",
        execution_mode: executionMode,
        llm_config: buildBackendLlmPayload(llmConfig),
      });
      setCurrentSession((prev) => (prev ? { ...prev, status: "running" } : prev));
      attachSse(currentSession.id);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "继续执行失败");
    }
  };

  const handleCancel = async () => {
    if (!currentSession) return;
    await cancelPipeline(currentSession.id);
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-50 text-slate-900">
      <Sidebar
        presets={presets}
        sessions={sessions}
        currentSession={currentSession}
        uploading={uploading}
        onCreateBlank={handleCreateBlank}
        onApplyPreset={handleApplyPreset}
        onSelectSession={openSession}
        onCloneSession={handleCloneSession}
        onDeleteSession={handleDeleteSession}
        onUploadFiles={handleUploadFiles}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopControlBar
          session={currentSession}
          activeTab={activeTab}
          executionMode={executionMode}
          llmConfig={llmConfig}
          terminalOpen={terminalOpen}
          onSelectTab={setActiveTab}
          onChangeMode={setExecutionMode}
          onRunAll={handleRunAll}
          onResumeNext={handleResumeNext}
          onCancel={handleCancel}
          onOpenByok={() => setByokOpen(true)}
          onToggleTerminal={() => setTerminalOpen((v) => !v)}
        />

        {errorBanner && (
          <div className="flex items-center justify-between border-b border-rose-200 bg-rose-50 px-5 py-2 text-xs text-rose-800">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{errorBanner}</span>
            </div>
            <button
              type="button"
              onClick={() => setErrorBanner(null)}
              className="font-semibold hover:underline"
            >
              关闭
            </button>
          </div>
        )}

        <main className="flex-1 overflow-y-auto p-5">
          {!currentSession ? (
            <div className="flex h-full flex-col items-center justify-center text-slate-400">
              <Sparkles className="mb-2 h-8 w-8 text-indigo-400" />
              <p className="text-sm">请从左侧选择一个样例或新建数学建模会话</p>
            </div>
          ) : activeTab === "problem" ? (
            <div className="mx-auto max-w-4xl space-y-4">
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
                <div className="mb-3 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <FileText className="h-4 w-4 text-indigo-600" />
                    <h2 className="text-sm font-semibold text-slate-900">数学建模赛题描述</h2>
                  </div>
                  <button
                    type="button"
                    onClick={saveProblemDraftIfNeeded}
                    className="rounded-lg border border-slate-200 px-3 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
                  >
                    保存题干修改
                  </button>
                </div>
                <textarea
                  value={problemDraft}
                  onChange={(e) => setProblemDraft(e.target.value)}
                  rows={12}
                  placeholder="在此粘贴数学建模题干，或在左侧上传 PDF / CSV / Excel 数据文件..."
                  className="w-full rounded-lg border border-slate-200 bg-slate-50/50 p-3.5 text-sm leading-relaxed text-slate-800 focus:border-indigo-500 focus:bg-white focus:outline-none"
                />
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-4xl rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600">
              阶段交互视图（{activeTab}）将在 Phase 4 完善；当前原始状态快照：
              <pre className="mt-3 max-h-96 overflow-auto rounded-lg bg-slate-900 p-4 font-mono text-xs text-slate-100">
                {JSON.stringify(currentSession.state, null, 2)}
              </pre>
            </div>
          )}
        </main>

        {/* Simple Log Panel (expanded into rich terminal drawer in Phase 4) */}
        {terminalOpen && currentSession && (
          <div className="h-52 border-t border-slate-800 bg-slate-950 px-4 py-3 text-slate-100">
            <div className="mb-1.5 flex items-center justify-between text-xs text-slate-400">
              <span>实时执行终端 ({currentSession.logs?.length || 0} 行)</span>
              <button
                type="button"
                onClick={() => setTerminalOpen(false)}
                className="hover:text-white"
              >
                收起
              </button>
            </div>
            <pre className="h-40 overflow-y-auto whitespace-pre-wrap font-mono text-[11px] leading-relaxed text-slate-200">
              {(currentSession.logs || []).join("\n") || "暂无执行日志..."}
            </pre>
          </div>
        )}
      </div>

      <ByokDrawer
        open={byokOpen}
        config={llmConfig}
        onChange={handleLlmConfigChange}
        onClose={() => setByokOpen(false)}
      />
    </div>
  );
}
