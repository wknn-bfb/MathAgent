"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, FileText, Sparkles } from "lucide-react";
import AnalysisView from "@/components/AnalysisView";
import ByokDrawer from "@/components/ByokDrawer";
import CoderView from "@/components/CoderView";
import ModelerView from "@/components/ModelerView";
import Sidebar from "@/components/Sidebar";
import TerminalDrawer from "@/components/TerminalDrawer";
import TopControlBar, { type WorkspaceTab } from "@/components/TopControlBar";
import WriterView from "@/components/WriterView";
import {
  cancelPipeline,
  cloneSession,
  createSession,
  createSessionFromPreset,
  deleteSession,
  executeCoderCode,
  exportSessionBundle,
  fetchPresets,
  fetchSession,
  fetchSessions,
  resolveSseUrl,
  resumePipeline,
  startRunPipeline,
  updateManuscript,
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
  AnalystOutput,
  ExecutionMode,
  HumanFeedback,
  LlmConfigState,
  ModelerOutput,
  PresetItem,
  Session,
  SessionSummary,
  WriterOutput,
} from "@/types/mathagent";

function stageToTab(stage?: string): WorkspaceTab {
  switch (stage) {
    case "analyst_done":
      return "analyst";
    case "modeler_done":
      return "modeler";
    case "coder_done":
      return "coder";
    case "writer_done":
      return "writer";
    default:
      return "problem";
  }
}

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
  const [cancelling, setCancelling] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const eventSourceRef = useRef<EventSource | null>(null);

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

  const openSession = useCallback(async (sessionId: string, jumpToStageTab = false) => {
    const { session } = await fetchSession(sessionId);
    setCurrentSession(session);
    setProblemDraft(session.problem_text || "");
    setExecutionMode(session.execution_mode || "auto");
    setCancelling(false);
    if (jumpToStageTab) {
      setActiveTab(stageToTab(session.current_stage));
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [presetList, sessionList] = await Promise.all([fetchPresets(), fetchSessions()]);
        if (cancelled) return;
        setPresets(presetList);
        setSessions(sessionList);
        if (sessionList.length > 0) {
          await openSession(sessionList[0].id, true);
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
          // ignore
        }
      });

      const handleStatePayload = (raw: string, nextStatus?: Session["status"], autoSwitch = true) => {
        try {
          const data = JSON.parse(raw);
          const nextStage = data.current_stage || data.state?.current_stage;
          setCurrentSession((prev) => {
            if (!prev || prev.id !== sessionId) return prev;
            const st = data.state || prev.state;
            return {
              ...prev,
              state: st,
              status: nextStatus || data.status || st.status || prev.status,
              current_stage: nextStage || prev.current_stage,
              metrics: data.metrics || st.metrics || prev.metrics,
            };
          });
          if (autoSwitch && nextStage) {
            setActiveTab(stageToTab(nextStage));
          }
        } catch {
          // ignore
        }
      };

      es.addEventListener("state", (ev) => {
        handleStatePayload((ev as MessageEvent).data);
        try {
          const parsed = JSON.parse((ev as MessageEvent).data);
          const st = parsed.state || {};
          const llmErr =
            st.analyst_result?.output?._llm_error ||
            st.modeler_result?.output?._llm_error ||
            st.writer_result?.output?._error;
          if (llmErr) {
            setErrorBanner(`模型调用异常（请检查右上角「配置 API Key」）：${llmErr}`);
          }
        } catch {
          // ignore
        }
      });
      es.addEventListener("paused", (ev) => {
        setCancelling(false);
        handleStatePayload((ev as MessageEvent).data, "paused");
        refreshSessionsList().catch(() => {});
      });
      es.addEventListener("cancelled", (ev) => {
        setCancelling(false);
        handleStatePayload((ev as MessageEvent).data, "cancelled", false);
        refreshSessionsList().catch(() => {});
      });
      es.addEventListener("error", (ev) => {
        const raw = (ev as MessageEvent).data;
        if (raw) {
          try {
            const data = JSON.parse(raw);
            if (data.message) setErrorBanner(data.message);
          } catch {
            // native SSE close
          }
        }
      });
      es.addEventListener("done", () => {
        setCancelling(false);
        es.close();
        eventSourceRef.current = null;
        openSession(sessionId, false).catch(() => {});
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
    setActiveTab(stageToTab(cloned.current_stage));
    await refreshSessionsList();
  };

  const handleDeleteSession = async (sessionId: string) => {
    await deleteSession(sessionId);
    const list = await refreshSessionsList();
    if (currentSession?.id === sessionId) {
      if (list.length > 0) {
        await openSession(list[0].id, true);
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
      await refreshSessionsList();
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

  const triggerResume = async (
    targetStage: string,
    overrideState?: Record<string, unknown>,
    humanFeedback?: HumanFeedback,
  ) => {
    if (!currentSession) return;
    setErrorBanner(null);
    try {
      setTerminalOpen(true);
      await resumePipeline(currentSession.id, {
        target_stage: targetStage,
        problem_text: problemDraft,
        execution_mode: executionMode,
        llm_config: buildBackendLlmPayload(llmConfig),
        override_state: overrideState,
        human_feedback: humanFeedback,
      });
      setCurrentSession((prev) => (prev ? { ...prev, status: "running" } : prev));
      attachSse(currentSession.id);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "继续执行失败");
    }
  };

  const handleCancel = async () => {
    if (!currentSession || cancelling) return;
    setCancelling(true);
    try {
      await cancelPipeline(currentSession.id);
    } catch (err) {
      setCancelling(false);
      setErrorBanner(err instanceof Error ? err.message : "中止失败");
    }
  };

  const isBusy = currentSession?.status === "running";

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-50 text-slate-900">
      <Sidebar
        presets={presets}
        sessions={sessions}
        currentSession={currentSession}
        uploading={uploading}
        onCreateBlank={handleCreateBlank}
        onApplyPreset={handleApplyPreset}
        onSelectSession={(sid) => openSession(sid, true)}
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
          cancelling={cancelling}
          onSelectTab={setActiveTab}
          onChangeMode={setExecutionMode}
          onRunAll={handleRunAll}
          onResumeNext={() => triggerResume("auto_next")}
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
                  rows={14}
                  placeholder="在此粘贴数学建模题干，或在左侧上传 PDF / CSV / Excel 数据文件..."
                  className="w-full rounded-lg border border-slate-200 bg-slate-50/50 p-3.5 text-sm leading-relaxed text-slate-800 focus:border-indigo-500 focus:bg-white focus:outline-none"
                />
              </div>
            </div>
          ) : activeTab === "analyst" ? (
            <AnalysisView
              session={currentSession}
              busy={isBusy}
              onSaveOverride={async (analystOut: AnalystOutput, analystNote: string) => {
                const updated = await updateSession(currentSession.id, {
                  override_state: {
                    analyst_result: { output: analystOut },
                    human_feedback: { analyst_note: analystNote },
                  },
                });
                setCurrentSession(updated);
              }}
              onRerunAnalyst={async (analystNote: string) => {
                await triggerResume("init", undefined, { analyst_note: analystNote });
              }}
              onContinueToModeler={async (analystOut: AnalystOutput, modelerNote: string) => {
                await triggerResume(
                  "analyst_done",
                  { analyst_result: { output: analystOut } },
                  { modeler_note: modelerNote },
                );
              }}
            />
          ) : activeTab === "modeler" ? (
            <ModelerView
              session={currentSession}
              busy={isBusy}
              onSaveOverride={async (modelerOut: ModelerOutput, modelerNote: string) => {
                const updated = await updateSession(currentSession.id, {
                  override_state: {
                    modeler_result: { output: modelerOut },
                    human_feedback: { modeler_note: modelerNote },
                  },
                });
                setCurrentSession(updated);
              }}
              onRerunModeler={async (modelerNote: string) => {
                await triggerResume("analyst_done", undefined, { modeler_note: modelerNote });
              }}
              onContinueToCoder={async (modelerOut: ModelerOutput, coderNote: string) => {
                await triggerResume(
                  "modeler_done",
                  { modeler_result: { output: modelerOut } },
                  { coder_note: coderNote, rerun_sub_questions: [] },
                );
              }}
            />
          ) : activeTab === "coder" ? (
            <CoderView
              session={currentSession}
              busy={isBusy}
              onRerunSubquestions={async (subIndices: number[], coderNote: string) => {
                await triggerResume("modeler_done", undefined, {
                  rerun_sub_questions: subIndices,
                  coder_note: coderNote,
                });
              }}
              onExecuteSandboxCode={async (subQ: number, code: string) => {
                setErrorBanner(null);
                try {
                  const res = await executeCoderCode(currentSession.id, subQ, code);
                  setCurrentSession(res.session);
                } catch (err) {
                  setErrorBanner(err instanceof Error ? err.message : "沙箱执行失败");
                }
              }}
              onContinueToWriter={async (writerNote: string) => {
                await triggerResume("coder_done", undefined, { writer_note: writerNote });
              }}
            />
          ) : (
            <WriterView
              session={currentSession}
              busy={isBusy}
              onSaveManuscript={async (sections: Partial<WriterOutput>) => {
                const res = await updateManuscript(currentSession.id, sections);
                setCurrentSession(res.session);
              }}
              onRewritePaper={async (writerNote: string) => {
                await triggerResume("coder_done", undefined, { writer_note: writerNote });
              }}
              onExportBundle={async () => {
                return exportSessionBundle(currentSession.id);
              }}
            />
          )}
        </main>

        {currentSession && (
          <TerminalDrawer
            open={terminalOpen}
            logs={currentSession.logs || []}
            metrics={currentSession.metrics || currentSession.state?.metrics}
            onClose={() => setTerminalOpen(false)}
            onClearView={() =>
              setCurrentSession((prev) => (prev ? { ...prev, logs: [] } : prev))
            }
          />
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
