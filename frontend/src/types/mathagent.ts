export type AgentName = "analyst" | "modeler" | "coder" | "writer";
export type ProviderType = "openai" | "anthropic";
export type ExecutionMode = "auto" | "step_by_step";
export type ContestMode = "cumcm" | "mcm";
export type SessionStatus = "idle" | "running" | "paused" | "cancelled" | "completed" | "error";
export type PipelineStage = "init" | "analyst_done" | "modeler_done" | "coder_done" | "writer_done";

export interface AgentLlmConfig {
  provider?: ProviderType;
  base_url?: string;
  api_key?: string;
  model?: string;
}

export interface LlmConfigState {
  default: Required<AgentLlmConfig>;
  agents: Partial<Record<AgentName, AgentLlmConfig & { enabled?: boolean }>>;
  tavily_api_key: string;
}

export interface KeyVariable {
  symbol: string;
  meaning: string;
  unit?: string;
  domain?: string;
}

export interface AnalystOutput {
  background?: string;
  objectives?: string[];
  constraints?: string[];
  key_variables?: Array<string | KeyVariable>;
  retrieved_cases?: string[];
  case_insights?: string;
  _llm_error?: string;
  _error?: string;
}

export interface RecommendedModel {
  name: string;
  reason?: string;
  suitable_for?: string;
  suitability?: string;
  rationale?: string;
  pros?: string | string[];
  cons?: string | string[];
  reference_source?: string;
  applicable_subquestions?: string[];
}

export interface ModelerOutput {
  recommended_models?: RecommendedModel[];
  assumptions?: string[];
  solution_framework?: string;
  rag_sources?: string[];
  _llm_error?: string;
  _error?: string;
}

export interface SubQuestionResult {
  sub_q: number;
  objective: string;
  code?: string;
  output?: string;
  stderr?: string;
  success?: boolean;
  verified?: boolean;
  verification_note?: string;
  constraint_checks?: Array<{ label: string; passed: boolean }>;
  plot_path?: string;
  plot_description?: string;
  image_base64?: string;
  numerical_results?: Record<string, unknown>;
}

export interface CoderOutput {
  sub_results?: SubQuestionResult[];
  numerical_results?: Record<string, unknown>;
  numerical_analysis?: string;
  plot_description?: string;
  plots?: string[];
  image_base64?: string;
  code_summary?: string;
  tmp_files?: string[];
  needs_review?: boolean;
  cancelled?: boolean;
}

export interface WriterOutput {
  abstract?: string;
  problem_restatement?: string;
  assumptions_section?: string;
  notations_table?: string;
  model_formulation?: string;
  result_analysis?: string;
  mode?: string;
  _error?: string;
}

export interface StageMetric {
  elapsed_ms: number;
  tokens_used: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  llm_calls: number;
  usage_source: string;
}

export interface PipelineMetrics {
  stages?: Partial<Record<AgentName, StageMetric>>;
  total_elapsed_ms?: number;
  total_tokens?: number;
  total_input_tokens?: number;
  total_output_tokens?: number;
  total_llm_calls?: number;
}

export interface HumanFeedback {
  analyst_note?: string;
  modeler_note?: string;
  coder_note?: string;
  writer_note?: string;
  rerun_sub_questions?: number[];
}

export interface GraphState {
  problem_text?: string;
  data_files?: string[];
  data_context?: string;
  session_id?: string;
  contest_mode?: ContestMode;
  execution_mode?: ExecutionMode;
  status?: SessionStatus;
  current_stage?: PipelineStage;
  human_feedback?: HumanFeedback;
  analyst_result?: {
    agent?: string;
    output?: AnalystOutput;
    tokens_used?: number;
    elapsed_ms?: number;
  };
  modeler_result?: {
    agent?: string;
    output?: ModelerOutput;
    tokens_used?: number;
    elapsed_ms?: number;
  };
  coder_result?: {
    agent?: string;
    output?: CoderOutput;
    tokens_used?: number;
    elapsed_ms?: number;
  };
  writer_result?: {
    agent?: string;
    output?: WriterOutput;
    tokens_used?: number;
    elapsed_ms?: number;
  };
  metrics?: PipelineMetrics;
  error_log?: Array<{ stage?: string; error?: string }>;
  needs_review?: boolean;
  last_export_filename?: string;
}

export interface Session {
  id: string;
  title: string;
  problem_text: string;
  preset_id: string;
  status: SessionStatus;
  current_stage: PipelineStage;
  execution_mode: ExecutionMode;
  needs_review: boolean;
  metrics: PipelineMetrics;
  state: GraphState;
  logs: string[];
  llm_meta: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface SessionSummary {
  id: string;
  title: string;
  preset_id: string;
  status: SessionStatus;
  current_stage: PipelineStage;
  execution_mode: ExecutionMode;
  needs_review: boolean;
  problem_preview: string;
  metrics: PipelineMetrics;
  models: string[];
  created_at: string;
  updated_at: string;
}

export interface PresetItem {
  id: string;
  title: string;
  category: string;
  difficulty: string;
  has_attachments: boolean;
  summary: string;
  problem_text: string;
}

export interface DemoItem {
  demo_key: string;
  title: string;
  contest_mode: ContestMode;
  models: string[];
  problem_preview: string;
}

export interface ConfigTestResponse {
  ok: boolean;
  message: string;
  latency_ms: number;
  multimodal: boolean;
  resolved: Record<string, unknown>;
  tavily?: {
    configured: boolean;
    ok: boolean | null;
    message: string;
  };
}
