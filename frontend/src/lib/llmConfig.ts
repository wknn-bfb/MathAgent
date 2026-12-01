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
    models: ["deepseek-flash", "deepseek-v4-pro"],
    hint: "DeepSeek V4 系列：deepseek-flash 兼顾速度与视觉，deepseek-v4-pro 适合重型推理与编程",
  },
  {
    id: "openai",
    label: "OpenAI",
    provider: "openai",
    base_url: "https://api.openai.com/v1",
    models: ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6-luna"],
    hint: "GPT-6 全系原生支持多模态直读图表",
  },
  {
    id: "anthropic",
    label: "Anthropic Claude",
    provider: "anthropic",
    base_url: "https://api.anthropic.com",
    models: ["claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2", "claude-haiku-5-5"],
    hint: "Claude 5.5/5.2 全系支持复杂代码推理与图表多模态写作",
  },
  {
    id: "dashscope",
    label: "阿里百炼 (Qwen)",
    provider: "openai",
    base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
    models: ["qwen4-max", "qwen3.7-plus", "qwen3.8-flash", "qwen3.8-omni-flash"],
    hint: "qwen4-max / qwen3.8-omni-flash 原生支持多模态图表解析",
  },
  {
    id: "zhipu",
    label: "智谱 GLM",
    provider: "openai",
    base_url: "https://open.bigmodel.cn/api/paas/v4",
    models: ["glm-5.3", "glm-5.3-Flash", "glm-5", "glm-4.7-flash"],
    hint: "GLM-5.3 系列支持原生多模态与泛编程推理",
  },
  {
    id: "ollama",
    label: "本地 Ollama",
    provider: "openai",
    base_url: "http://127.0.0.1:11434/v1",
    models: ["qwen3.8:27b", "qwen2.5:14b", "llama3.1:8b"],
    hint: "本地离线部署开源权重（API Key 可填 ollama）",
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
  "deepseek-flash",
  "gpt-4o",
  "gpt-4.1",
  "gpt-5",
  "gpt-6",
  "claude-3",
  "claude-sonnet",
  "claude-opus",
  "claude-haiku",
  "claude-fable",
  "qwen-vl",
  "qwen2.5-vl",
  "qwen3.8-omni",
  "qwen4-max",
  "glm-4v",
  "glm-4.5v",
  "glm-4.6v",
  "glm-5",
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
      model: "deepseek-flash",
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
