import type { AgentLlmConfig, AgentName, LlmConfigState, ProviderType } from "@/types/mathagent";

const STORAGE_KEY = "mathagent.byok.v1";

export interface ProviderPreset {
  id: string;
  label: string;
  provider: ProviderType;
  base_url: string;
  models: string[];
  hint: string;
}

export const PROVIDER_PRESETS: ProviderPreset[] = [
  {
    id: "deepseek",
    label: "DeepSeek",
    provider: "openai",
    base_url: "https://api.deepseek.com/v1",
    models: ["deepseek-chat", "deepseek-reasoner"],
    hint: "高性价比推理主力，适合 Analyst / Modeler / Coder",
  },
  {
    id: "openai",
    label: "OpenAI",
    provider: "openai",
    base_url: "https://api.openai.com/v1",
    models: ["gpt-4o", "gpt-4.1", "o3-mini"],
    hint: "gpt-4o / gpt-4.1 支持 Writer 多模态图表直读",
  },
  {
    id: "anthropic",
    label: "Anthropic Claude",
    provider: "anthropic",
    base_url: "https://api.anthropic.com",
    models: ["claude-sonnet-4-20250514", "claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022"],
    hint: "支持代码推理与图表多模态理解",
  },
  {
    id: "dashscope",
    label: "阿里百炼 (Qwen)",
    provider: "openai",
    base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
    models: ["qwen-plus", "qwen-max", "qwen-vl-max", "qwen2.5-vl-72b-instruct"],
    hint: "qwen-vl-max 支持 Writer 图表视觉分析",
  },
  {
    id: "zhipu",
    label: "智谱 GLM",
    provider: "openai",
    base_url: "https://open.bigmodel.cn/api/paas/v4",
    models: ["glm-4-plus", "glm-4v-plus"],
    hint: "glm-4v-plus 支持多模态图表分析",
  },
  {
    id: "ollama",
    label: "本地 Ollama",
    provider: "openai",
    base_url: "http://127.0.0.1:11434/v1",
    models: ["qwen2.5:14b", "deepseek-r1:14b", "llama3.1:8b"],
    hint: "本地离线模型（API Key 可填 ollama）",
  },
  {
    id: "custom",
    label: "自定义兼容网关",
    provider: "openai",
    base_url: "",
    models: [],
    hint: "任意 OpenAI Compatible / OneAPI / NewAPI 中转站",
  },
];

const MULTIMODAL_PREFIXES = [
  "gpt-4o",
  "gpt-4.1",
  "gpt-5",
  "claude-3",
  "claude-sonnet",
  "claude-opus",
  "claude-haiku",
  "qwen-vl",
  "qwen2.5-vl",
  "glm-4v",
  "gemini-",
];

export function isModelMultimodal(modelName?: string): boolean {
  const name = (modelName || "").trim().toLowerCase();
  return MULTIMODAL_PREFIXES.some((prefix) => name.startsWith(prefix));
}

export function createEmptyLlmConfig(): LlmConfigState {
  return {
    default: {
      provider: "openai",
      base_url: "https://api.deepseek.com/v1",
      api_key: "",
      model: "deepseek-chat",
    },
    agents: {},
    tavily_api_key: "",
  };
}

export function loadLlmConfig(): LlmConfigState {
  if (typeof window === "undefined") return createEmptyLlmConfig();
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return createEmptyLlmConfig();
    const parsed = JSON.parse(raw);
    const base = createEmptyLlmConfig();
    return {
      default: { ...base.default, ...(parsed.default || {}) },
      agents: parsed.agents || {},
      tavily_api_key: parsed.tavily_api_key || "",
    };
  } catch {
    return createEmptyLlmConfig();
  }
}

export function saveLlmConfig(cfg: LlmConfigState): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(STORAGE_KEY, JSON.stringify(cfg));
}

export function clearLlmConfig(): LlmConfigState {
  const empty = createEmptyLlmConfig();
  if (typeof window !== "undefined") {
    window.localStorage.removeItem(STORAGE_KEY);
  }
  return empty;
}

/**
 * Convert UI LlmConfigState into the compact dict expected by backend utils/llm_factory.py.
 * Disabled per-agent overrides are omitted so they inherit default cleanly.
 */
export function buildBackendLlmPayload(cfg: LlmConfigState): Record<string, unknown> {
  const payload: Record<string, unknown> = {
    default: {
      provider: cfg.default.provider,
      base_url: cfg.default.base_url.trim(),
      api_key: cfg.default.api_key.trim(),
      model: cfg.default.model.trim(),
    },
    tavily_api_key: cfg.tavily_api_key.trim(),
  };

  (["analyst", "modeler", "coder", "writer"] as AgentName[]).forEach((agent) => {
    const item = cfg.agents[agent];
    if (item && item.enabled) {
      const clean: AgentLlmConfig = {};
      if (item.provider) clean.provider = item.provider;
      if (item.base_url?.trim()) clean.base_url = item.base_url.trim();
      if (item.api_key?.trim()) clean.api_key = item.api_key.trim();
      if (item.model?.trim()) clean.model = item.model.trim();
      if (Object.keys(clean).length > 0) {
        payload[agent] = clean;
      }
    }
  });

  return payload;
}

export function resolveUiAgentModel(cfg: LlmConfigState, agent: AgentName): string {
  const ov = cfg.agents[agent];
  if (ov?.enabled && ov.model?.trim()) return ov.model.trim();
  return cfg.default.model.trim() || "(未设置)";
}
