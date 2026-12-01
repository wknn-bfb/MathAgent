"""
utils/llm_factory.py — 运行时 LLM 配置工厂（BYOK）、Token 统计与连通性测试

支持：
  1. 请求级覆盖每个 Agent（analyst / modeler / coder / writer）的 provider / base_url / api_key / model / temperature
  2. 支持 OpenAI 兼容接口（DeepSeek / OpenAI / SiliconFlow / Qwen / Ollama / vLLM 等）与 Anthropic
  3. 支持通过 ContextVar 在管线与 MCP 工具内部透明传递配置（不破坏现有函数签名）
  4. 精确收集每次 LLM 调用的真实 input_tokens / output_tokens / total_tokens
"""
from __future__ import annotations

import contextvars
import threading
import time
from contextlib import contextmanager
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

import config


# ── ContextVars：透传运行时配置与取消事件 ──────────────────────────────────────

_RUNTIME_LLM_CFG: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "mathagent_runtime_llm_cfg", default=None
)
_CURRENT_USAGE_TRACKER: contextvars.ContextVar["UsageTrackerCallback | None"] = (
    contextvars.ContextVar("mathagent_usage_tracker", default=None)
)
_CANCEL_EVENT: contextvars.ContextVar[threading.Event | None] = (
    contextvars.ContextVar("mathagent_cancel_event", default=None)
)


class PipelineCancelledError(RuntimeError):
    """Raised when an execution step is aborted via cancel_event."""


def get_cancel_event() -> threading.Event | None:
    return _CANCEL_EVENT.get()


def is_cancelled(cancel_event: threading.Event | None = None) -> bool:
    ev = cancel_event if cancel_event is not None else _CANCEL_EVENT.get()
    return bool(ev is not None and ev.is_set())


@contextmanager
def use_cancel_event(cancel_event: threading.Event | None):
    if cancel_event is None:
        yield get_cancel_event()
        return
    token = _CANCEL_EVENT.set(cancel_event)
    try:
        yield cancel_event
    finally:
        _CANCEL_EVENT.reset(token)


def get_runtime_llm_config() -> dict | None:
    return _RUNTIME_LLM_CFG.get()


@contextmanager
def use_runtime_llm_config(llm_config: dict | None):
    """在作用域内绑定运行时 LLM 配置，结束后自动恢复"""
    if llm_config is None:
        yield get_runtime_llm_config()
        return
    token = _RUNTIME_LLM_CFG.set(llm_config)
    try:
        yield llm_config
    finally:
        _RUNTIME_LLM_CFG.reset(token)


# ── Token 与调用次数追踪 ───────────────────────────────────────────────────────

class UsageTrackerCallback(BaseCallbackHandler):
    """收集单次 Agent 执行期间所有 LLM 调用的真实 Token 消耗"""

    def __init__(self) -> None:
        super().__init__()
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.llm_calls = 0

    def on_llm_end(self, response, **kwargs) -> None:
        self.llm_calls += 1
        found = False

        llm_output = getattr(response, "llm_output", None) or {}
        token_usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
        if isinstance(token_usage, dict) and token_usage:
            in_tok = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
            out_tok = int(token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0)
            tot_tok = int(token_usage.get("total_tokens") or (in_tok + out_tok))
            if in_tok or out_tok or tot_tok:
                self.input_tokens += in_tok
                self.output_tokens += out_tok
                self.total_tokens += tot_tok
                found = True

        if not found:
            for gen_list in (getattr(response, "generations", None) or []):
                for gen in gen_list:
                    msg = getattr(gen, "message", None)
                    usage_meta = getattr(msg, "usage_metadata", None) if msg else None
                    if isinstance(usage_meta, dict) and usage_meta:
                        in_tok = int(usage_meta.get("input_tokens") or 0)
                        out_tok = int(usage_meta.get("output_tokens") or 0)
                        tot_tok = int(usage_meta.get("total_tokens") or (in_tok + out_tok))
                        self.input_tokens += in_tok
                        self.output_tokens += out_tok
                        self.total_tokens += tot_tok
                        found = True
                        break
                if found:
                    break

    def record_raw_usage(self, usage_obj: Any) -> None:
        """用于原生 OpenAI SDK 返回的 resp.usage 统计"""
        self.llm_calls += 1
        if usage_obj is None:
            return
        in_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        tot_tok = int(getattr(usage_obj, "total_tokens", 0) or (in_tok + out_tok))
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.total_tokens += tot_tok

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens":  self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens":  self.total_tokens,
            "llm_calls":     self.llm_calls,
            "usage_source":  "api" if self.total_tokens > 0 else "estimated",
        }


@contextmanager
def track_usage():
    """统计某次 Agent 运行过程中的真实 Token 消耗"""
    tracker = UsageTrackerCallback()
    token = _CURRENT_USAGE_TRACKER.set(tracker)
    try:
        yield tracker
    finally:
        _CURRENT_USAGE_TRACKER.reset(token)


def get_current_usage_tracker() -> UsageTrackerCallback | None:
    return _CURRENT_USAGE_TRACKER.get()


# ── 配置解析 ──────────────────────────────────────────────────────────────────

_DEFAULT_MODELS = {
    "analyst": lambda: config.ANALYST_MODEL,
    "modeler": lambda: config.MODELER_MODEL,
    "coder":   lambda: config.CODER_MODEL,
    "writer":  lambda: config.WRITER_MODEL,
}

_DEFAULT_TEMPERATURES = {
    "analyst": 0.3,
    "modeler": 0.3,
    "coder":   0.2,
    "writer":  0.5,
}


def _merge_non_empty(base: dict, override: dict | None) -> dict:
    out = dict(base)
    if not isinstance(override, dict):
        return out
    for k, v in override.items():
        if v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        out[k] = v.strip() if isinstance(v, str) else v
    return out


def resolve_agent_config(
    agent_name: str,
    runtime_cfg: dict | None = None,
) -> dict[str, Any]:
    """
    合并三级配置：config.py/.env 默认 -> runtime_cfg['default'] -> runtime_cfg[agent_name]
    """
    eff_cfg = runtime_cfg if runtime_cfg is not None else get_runtime_llm_config()
    eff_cfg = eff_cfg or {}

    default_model_fn = _DEFAULT_MODELS.get(agent_name, lambda: config.ANALYST_MODEL)
    merged: dict[str, Any] = {
        "provider":    "",
        "base_url":    "",
        "api_key":     "",
        "model":       default_model_fn(),
        "temperature": _DEFAULT_TEMPERATURES.get(agent_name, 0.3),
        "is_multimodal": None,
    }

    merged = _merge_non_empty(merged, eff_cfg.get("default"))
    merged = _merge_non_empty(merged, eff_cfg.get(agent_name))

    model = merged["model"]
    provider = (merged.get("provider") or "").lower()
    if not provider:
        provider = "anthropic" if model.lower().startswith("claude") else "openai_compatible"
    merged["provider"] = provider

    if not merged.get("api_key"):
        if provider == "anthropic":
            merged["api_key"] = config.ANTHROPIC_API_KEY or ""
        elif "deepseek" in model.lower():
            merged["api_key"] = config.DEEPSEEK_API_KEY or ""
        else:
            merged["api_key"] = config.OPENAI_API_KEY or config.DEEPSEEK_API_KEY or ""

    if provider != "anthropic" and not merged.get("base_url"):
        if "deepseek" in model.lower():
            merged["base_url"] = config.DEEPSEEK_BASE_URL

    explicit_mm = merged.get("is_multimodal")
    if isinstance(explicit_mm, bool):
        merged["is_multimodal"] = explicit_mm
    else:
        merged["is_multimodal"] = config.is_model_multimodal(model)

    return merged


def resolve_tavily_key(runtime_cfg: dict | None = None) -> str:
    eff_cfg = runtime_cfg if runtime_cfg is not None else get_runtime_llm_config()
    if isinstance(eff_cfg, dict) and eff_cfg.get("tavily_api_key"):
        return str(eff_cfg["tavily_api_key"]).strip()
    return config.TAVILY_API_KEY or ""


def is_writer_multimodal(runtime_cfg: dict | None = None) -> bool:
    resolved = resolve_agent_config("writer", runtime_cfg)
    return bool(resolved.get("is_multimodal"))


def create_chat_model(
    agent_name: str,
    runtime_cfg: dict | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: float = 90.0,
    max_retries: int = 1,
):
    """创建与运行时配置及 Token 统计绑定的 LangChain ChatModel"""
    resolved = resolve_agent_config(agent_name, runtime_cfg)
    temp = resolved["temperature"] if temperature is None else temperature

    tracker = get_current_usage_tracker()
    callbacks = [tracker] if tracker is not None else None

    if resolved["provider"] == "anthropic":
        kwargs: dict[str, Any] = {
            "model":       resolved["model"],
            "api_key":     resolved["api_key"] or None,
            "temperature": temp,
            "max_tokens":  max_tokens or 2000,
            "timeout":     timeout,
            "max_retries": max_retries,
        }
        if resolved.get("base_url"):
            kwargs["anthropic_api_url"] = resolved["base_url"]
        if callbacks:
            kwargs["callbacks"] = callbacks
        return ChatAnthropic(**kwargs)

    kwargs = {
        "model":       resolved["model"],
        "api_key":     resolved["api_key"] or None,
        "temperature": temp,
        "timeout":     timeout,
        "max_retries": max_retries,
    }
    if resolved.get("base_url"):
        kwargs["base_url"] = resolved["base_url"]
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if callbacks:
        kwargs["callbacks"] = callbacks
    return ChatOpenAI(**kwargs)


def create_openai_client(agent_name: str, runtime_cfg: dict | None = None):
    """创建兼容 OpenAI SDK 的原生客户端（用于辅助摘要生成等短调用）"""
    from openai import OpenAI

    resolved = resolve_agent_config(agent_name, runtime_cfg)
    kwargs: dict[str, Any] = {
        "api_key":     resolved["api_key"] or None,
        "timeout":     60.0,
        "max_retries": 1,
    }
    if resolved.get("base_url"):
        kwargs["base_url"] = resolved["base_url"]
    return OpenAI(**kwargs), resolved["model"]


def mask_llm_config(runtime_cfg: dict | None) -> dict | None:
    """脱敏运行时配置中的 api_key，避免在日志或状态快照中明文暴露"""
    if not runtime_cfg:
        return runtime_cfg
    masked: dict[str, Any] = {}
    for k, v in runtime_cfg.items():
        if isinstance(v, dict):
            sub = dict(v)
            if sub.get("api_key"):
                raw = str(sub["api_key"])
                sub["api_key"] = f"{raw[:4]}***{raw[-3:]}" if len(raw) > 8 else "***"
            masked[k] = sub
        elif "key" in k.lower() and isinstance(v, str) and v:
            masked[k] = f"{v[:4]}***{v[-3:]}" if len(v) > 8 else "***"
        else:
            masked[k] = v
    return masked


# ── 连通性测试（供 API /api/config/test 使用）─────────────────────────────────

def test_llm_connection(agent_cfg: dict, agent_name: str = "analyst") -> dict[str, Any]:
    """用极小请求（max_tokens=8）探测用户填入的 base_url + api_key + model 是否可用"""
    start = time.time()
    wrapped = {agent_name: agent_cfg}
    resolved = resolve_agent_config(agent_name, wrapped)
    resolved_meta = {
        "provider": resolved.get("provider", ""),
        "base_url": resolved.get("base_url", ""),
        "model": resolved.get("model", ""),
    }

    if not resolved.get("api_key"):
        msg = "未提供 API Key"
        return {
            "ok": False,
            "latency_ms": 0,
            "model": resolved.get("model", ""),
            "provider": resolved.get("provider", ""),
            "is_multimodal": resolved.get("is_multimodal", False),
            "multimodal": resolved.get("is_multimodal", False),
            "reply_preview": "",
            "message": msg,
            "resolved": resolved_meta,
            "error": msg,
        }
    try:
        llm = create_chat_model(
            agent_name,
            runtime_cfg=wrapped,
            temperature=0.0,
            max_tokens=8,
            timeout=15.0,
            max_retries=0,
        )
        resp = llm.invoke("Reply with OK")
        content = getattr(resp, "content", str(resp))
        preview = str(content).strip()[:60]
        return {
            "ok": True,
            "latency_ms": int((time.time() - start) * 1000),
            "model": resolved["model"],
            "provider": resolved["provider"],
            "is_multimodal": resolved["is_multimodal"],
            "multimodal": resolved["is_multimodal"],
            "reply_preview": preview,
            "message": f"连接成功 ({resolved['model']})：{preview}",
            "resolved": resolved_meta,
            "error": "",
        }
    except Exception as e:
        err_msg = str(e)
        return {
            "ok": False,
            "latency_ms": int((time.time() - start) * 1000),
            "model": resolved["model"],
            "provider": resolved["provider"],
            "is_multimodal": resolved["is_multimodal"],
            "multimodal": resolved["is_multimodal"],
            "reply_preview": "",
            "message": f"连接失败：{err_msg}",
            "resolved": resolved_meta,
            "error": err_msg,
        }
