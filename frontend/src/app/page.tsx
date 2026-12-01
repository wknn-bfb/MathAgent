"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, Check, Copy, FileText, Info, Sparkles } from "lucide-react";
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
  createSessionFromDemo,
  createSessionFromPreset,
  deleteSession,
  executeCoderCode,
  exportSessionBundle,
  fetchDemos,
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
  STATIC_DEMO_ITEMS,
  STATIC_DEMO_SESSIONS,
  STATIC_DEMO_SUMMARIES,
} from "@/lib/demoData";
import {
  buildBackendLlmPayload,
  createEmptyLlmConfig,
  loadLlmConfig,
  saveLlmConfig,
} from "@/lib/llmConfig";
import type {
  AnalystOutput,
  ContestMode,
  DemoItem,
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
  const [demos, setDemos] = useState<DemoItem[]>(STATIC_DEMO_ITEMS);
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [currentSession, setCurrentSession] = useState<Session | null>(null);
  const [problemDraft, setProblemDraft] = useState("");
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("problem");
  const [executionMode, setExecutionMode] = useState<ExecutionMode>("auto");
  const [contestMode, setContestMode] = useState<ContestMode>("cumcm");
  const [llmConfig, setLlmConfig] = useState<LlmConfigState>(createEmptyLlmConfig);
  const [byokOpen, setByokOpen] = useState(false);
  const [terminalOpen, setTerminalOpen] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [demoMode, setDemoMode] = useState(false);
  const [copiedDocker, setCopiedDocker] = useState(false);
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

  const applyLocalSession = useCallback((s: Session, jumpToStageTab = false) => {
    setCurrentSession(s);
    setProblemDraft(s.problem_text || "");
    setExecutionMode(s.execution_mode || "auto");
    setContestMode((s.state?.contest_mode as ContestMode) || "cumcm");
    setCancelling(false);
    if (jumpToStageTab) {
      setActiveTab(stageToTab(s.current_stage));
    }
  }, []);

  const openSession = useCallback(
    async (sessionId: string, jumpToStageTab = false) => {
      if (demoMode) {
        const found = STATIC_DEMO_SESSIONS.find((s) => s.id === sessionId);
        if (found) applyLocalSession(found, jumpToStageTab);
        return;
      }
      const { session } = await fetchSession(sessionId);
      applyLocalSession(session, jumpToStageTab);
    },
    [demoMode, applyLocalSession],
  );

  // Boot: try live FastAPI backend; gracefully enter Read-Only Static Showcase Demo if static build or unreachable
  useEffect(() => {
    let cancelled = false;
    const enterStaticDemo = () => {
      if (cancelled) return;
      setDemoMode(true);
      setDemos(STATIC_DEMO_ITEMS);
      setSessions(STATIC_DEMO_SUMMARIES);
      applyLocalSession(STATIC_DEMO_SESSIONS[0], true);
    };

    if (process.env.NEXT_PUBLIC_STATIC_DEMO === "true") {
      enterStaticDemo();
      return () => {
        cancelled = true;
      };
    }

    (async () => {
      try {
        const [demoList, presetList, sessionList] = await Promise.all([
          fetchDemos().catch(() => STATIC_DEMO_ITEMS),
          fetchPresets(),
          fetchSessions(),
        ]);
        if (cancelled) return;
        setDemos(demoList);
        setPresets(presetList);
        setSessions(sessionList);
        if (sessionList.length > 0) {
          await openSession(sessionList[0].id, true);
        } else if (demoList.length > 0) {
          const demoSession = await createSessionFromDemo(demoList[0].demo_key);
          if (cancelled) return;
          applyLocalSession(demoSession, true);
          await refreshSessionsList();
        } else if (presetList.length > 0) {
          const created = await createSessionFromPreset(presetList[0].id);
          if (cancelled) return;
          applyLocalSession(created, false);
          await refreshSessionsList();
        }
      } catch {
        // Static hosting (Vercel / GitHub Pages) without backend -> Zero-Config Showcase Mode
        enterStaticDemo();
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [applyLocalSession, openSession, refreshSessionsList]);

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
    if (demoMode) return;
    setErrorBanner(null);
    const created = await createSession({
      title: "新数学建模会话",
      execution_mode: executionMode,
      contest_mode: contestMode,
    });
    applyLocalSession(created, false);
    setActiveTab("problem");
    await refreshSessionsList();
  };

  const handleApplyDemo = async (demoKey: string) => {
    setErrorBanner(null);
    if (demoMode) {
      const target = STATIC_DEMO_SESSIONS.find((d) => d.preset_id === demoKey);
      if (target) applyLocalSession(target, true);
      return;
    }
    const created = await createSessionFromDemo(demoKey);
    applyLocalSession(created, true);
    await refreshSessionsList();
  };

  const handleApplyPreset = async (presetId: string) => {
    if (demoMode) return;
    setErrorBanner(null);
    const created = await createSessionFromPreset(presetId);
    applyLocalSession(created, false);
    setActiveTab("problem");
    await refreshSessionsList();
  };

  const handleCloneSession = async (sessionId: string) => {
    if (demoMode) return;
    const cloned = await cloneSession(sessionId);
    applyLocalSession(cloned, true);
    await refreshSessionsList();
  };

  const handleDeleteSession = async (sessionId: string) => {
    if (demoMode) return;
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
    if (!currentSession || demoMode) return;
    setUploading(true);
    setErrorBanner(null);
    try {
      const res = await uploadSessionFiles(currentSession.id, files, appendPdfToProblem);
      applyLocalSession(res.session, false);
      await refreshSessionsList();
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "上传失败");
    } finally {
      setUploading(false);
    }
  };

  const saveProblemDraftIfNeeded = async () => {
    if (!currentSession || demoMode) return;
    const curMode = (currentSession.state?.contest_mode as ContestMode) || "cumcm";
    if (problemDraft !== currentSession.problem_text || contestMode !== curMode) {
      const updated = await updateSession(currentSession.id, {
        problem_text: problemDraft,
        execution_mode: executionMode,
        contest_mode: contestMode,
      });
      setCurrentSession(updated);
      await refreshSessionsList();
    }
  };

  const handleChangeContestMode = async (nextMode: ContestMode) => {
    setContestMode(nextMode);
    if (currentSession && !demoMode && currentSession.status !== "running") {
      const updated = await updateSession(currentSession.id, { contest_mode: nextMode });
      setCurrentSession(updated);
    }
  };

  const handleRunAll = async () => {
    if (!currentSession || demoMode) return;
    setErrorBanner(null);
    try {
      await saveProblemDraftIfNeeded();
      setTerminalOpen(true);
      await startRunPipeline(currentSession.id, {
        problem_text: problemDraft,
        execution_mode: executionMode,
        contest_mode: contestMode,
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
    if (!currentSession || demoMode) return;
    setErrorBanner(null);
    try {
      setTerminalOpen(true);
      await resumePipeline(currentSession.id, {
        target_stage: targetStage,
        problem_text: problemDraft,
        execution_mode: executionMode,
        contest_mode: contestMode,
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
    if (!currentSession || cancelling || demoMode) return;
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
        demos={demos}
        presets={presets}
        sessions={sessions}
        currentSession={currentSession}
        uploading={uploading}
        demoMode={demoMode}
        onCreateBlank={handleCreateBlank}
        onApplyDemo={handleApplyDemo}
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
          contestMode={contestMode}
          llmConfig={llmConfig}
          terminalOpen={terminalOpen}
          cancelling={cancelling}
          demoMode={demoMode}
          onSelectTab={setActiveTab}
          onChangeMode={setExecutionMode}
          onChangeContestMode={handleChangeContestMode}
          onRunAll={handleRunAll}
          onResumeNext={() => triggerResume("auto_next")}
          onCancel={handleCancel}
          onOpenByok={() => setByokOpen(true)}
          onToggleTerminal={() => setTerminalOpen((v) => !v)}
        />

        {demoMode && (
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-indigo-200 bg-indigo-50/90 px-5 py-2 text-xs text-indigo-900">
            <div className="flex items-center gap-2">
              <Info className="h-4 w-4 shrink-0 text-indigo-600" />
              <span>
                <strong>零配置展示模式</strong>：正在浏览完整跑通的国赛 / 美赛演示产物（无需 API Key）。如需跑自己的赛题与在线 Python 沙箱，请在本地一键启动：
              </span>
            </div>
            <button
              type="button"
              onClick={async () => {
                await navigator.clipboard.writeText("docker compose up --build");
                setCopiedDocker(true);
                setTimeout(() => setCopiedDocker(false), 1800);
              }}
              className="inline-flex items-center gap-1.5 rounded-md border border-indigo-200 bg-white px-2.5 py-1 font-mono text-[11px] font-semibold text-indigo-700 hover:bg-indigo-50"
            >
              {copiedDocker ? <Check className="h-3 w-3 text-emerald-600" /> : <Copy className="h-3 w-3" />}
              {copiedDocker ? "已复制命令" : "docker compose up --build"}
            </button>
          </div>
        )}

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
              <p className="text-sm">请从左侧选择一个 Demo 样例或新建数学建模会话</p>
            </div>
          ) : activeTab === "problem" ? (
            <div className="mx-auto max-w-4xl space-y-4">
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
                <div className="mb-3 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <FileText className="h-4 w-4 text-indigo-600" />
                    <h2 className="text-sm font-semibold text-slate-900">数学建模赛题描述</h2>
                  </div>
                  {!demoMode && (
                    <button
                      type="button"
                      onClick={saveProblemDraftIfNeeded}
                      className="rounded-lg border border-slate-200 px-3 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
                    >
                      保存题干修改
                    </button>
                  )}
                </div>
                <textarea
                  value={problemDraft}
                  readOnly={demoMode}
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
              demoMode={demoMode}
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
              demoMode={demoMode}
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
              demoMode={demoMode}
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
              demoMode={demoMode}
              onSaveManuscript={async (sections: Partial<WriterOutput>) => {
                if (demoMode) return;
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
