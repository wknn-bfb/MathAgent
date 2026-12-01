import type {
  ConfigTestResponse,
  ContestMode,
  DemoItem,
  ExecutionMode,
  HumanFeedback,
  PresetItem,
  Session,
  SessionSummary,
} from "@/types/mathagent";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  const text = await res.text();
  let data: Record<string, unknown> = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    const msg =
      (typeof data.detail === "string" && data.detail) ||
      (typeof data.message === "string" && data.message) ||
      `请求失败 (${res.status})`;
    throw new Error(msg);
  }
  return data as T;
}

export async function fetchHealth(): Promise<{ ok: boolean; version: string }> {
  return requestJson("/api/health");
}

export async function fetchPresets(): Promise<PresetItem[]> {
  const data = await requestJson<{ presets: PresetItem[] }>("/api/presets");
  return data.presets;
}

export async function fetchDemos(): Promise<DemoItem[]> {
  const data = await requestJson<{ demos: DemoItem[] }>("/api/demos");
  return data.demos;
}

export async function createSessionFromDemo(demoKey: string): Promise<Session> {
  const data = await requestJson<{ session: Session }>(
    `/api/demos/${encodeURIComponent(demoKey)}/session`,
    { method: "POST" },
  );
  return data.session;
}

export async function createSessionFromPreset(presetId: string): Promise<Session> {
  const data = await requestJson<{ session: Session }>(
    `/api/presets/${encodeURIComponent(presetId)}/session`,
    { method: "POST" },
  );
  return data.session;
}

export async function fetchSessions(): Promise<SessionSummary[]> {
  const data = await requestJson<{ sessions: SessionSummary[] }>("/api/sessions");
  return data.sessions;
}

export async function createSession(payload: {
  title?: string;
  problem_text?: string;
  preset_id?: string;
  execution_mode?: ExecutionMode;
  contest_mode?: ContestMode;
}): Promise<Session> {
  const data = await requestJson<{ session: Session }>("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return data.session;
}

export async function fetchSession(
  sessionId: string,
): Promise<{ session: Session; active: boolean }> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}`);
}

export async function updateSession(
  sessionId: string,
  payload: {
    title?: string;
    problem_text?: string;
    execution_mode?: ExecutionMode;
    contest_mode?: ContestMode;
    override_state?: Record<string, unknown>;
  },
): Promise<Session> {
  const data = await requestJson<{ session: Session }>(
    `/api/sessions/${encodeURIComponent(sessionId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
  return data.session;
}

export async function cloneSession(sessionId: string, title?: string): Promise<Session> {
  const data = await requestJson<{ session: Session }>(
    `/api/sessions/${encodeURIComponent(sessionId)}/clone`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(title ? { title } : {}),
    },
  );
  return data.session;
}

export async function deleteSession(sessionId: string): Promise<void> {
  await requestJson(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
}

export async function uploadSessionFiles(
  sessionId: string,
  files: File[],
  appendPdfToProblem = true,
): Promise<{
  session: Session;
  uploaded: string[];
  extracted_pdfs: Array<{ filename: string; text: string; chars: number }>;
  data_context: string;
}> {
  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  form.append("append_pdf_to_problem", appendPdfToProblem ? "true" : "false");
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/upload`, {
    method: "POST",
    body: form,
  });
}

export async function testLlmConfig(payload: {
  agent?: string;
  provider?: string;
  base_url?: string;
  api_key?: string;
  model?: string;
  tavily_api_key?: string;
  verify_tavily?: boolean;
}): Promise<ConfigTestResponse> {
  return requestJson("/api/config/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function startRunPipeline(
  sessionId: string,
  payload: {
    problem_text?: string;
    execution_mode: ExecutionMode;
    contest_mode?: ContestMode;
    llm_config: Record<string, unknown>;
    human_feedback?: HumanFeedback;
    override_state?: Record<string, unknown>;
  },
): Promise<void> {
  await requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function resumePipeline(
  sessionId: string,
  payload: {
    target_stage?: string;
    problem_text?: string;
    execution_mode?: ExecutionMode;
    contest_mode?: ContestMode;
    llm_config: Record<string, unknown>;
    human_feedback?: HumanFeedback;
    override_state?: Record<string, unknown>;
  },
): Promise<void> {
  await requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/resume`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function cancelPipeline(sessionId: string): Promise<void> {
  await requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/cancel`, {
    method: "POST",
  });
}

export async function updateManuscript(
  sessionId: string,
  payload: {
    abstract?: string;
    problem_restatement?: string;
    assumptions_section?: string;
    notations_table?: string;
    model_formulation?: string;
    result_analysis?: string;
  },
): Promise<{ session: Session; full_markdown: string }> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/manuscript`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function exportSessionBundle(
  sessionId: string,
): Promise<{ filename: string; download_url: string }> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/export`, {
    method: "POST",
  });
}

export async function executeCoderCode(
  sessionId: string,
  subQ: number,
  code: string,
): Promise<{ session: Session }> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/coder/execute`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sub_q: subQ, code }),
  });
}

export function resolveSseUrl(sessionId: string): string {
  if (typeof window !== "undefined" && window.location.port === "3000") {
    return `${window.location.protocol}//${window.location.hostname}:8000/api/sessions/${encodeURIComponent(
      sessionId,
    )}/events`;
  }
  return `/api/sessions/${encodeURIComponent(sessionId)}/events`;
}
