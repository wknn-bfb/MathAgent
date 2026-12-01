"""
config.py — MathAgent 全局配置
所有模型名、路径、超参数集中在此，用户只需改这一个文件。
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 项目根目录（config.py 所在目录），所有路径基于此
# 不管从哪里右键运行脚本，路径都正确
ROOT = Path(__file__).parent.resolve()

load_dotenv(ROOT / ".env")

def _root(*parts) -> str:
    """拼接项目根目录下的路径，返回字符串"""
    return str(ROOT.joinpath(*parts))


# ── LLM 模型配置（可逐 Agent 单独覆盖）────────────────────────────
ANALYST_MODEL   = os.getenv("ANALYST_MODEL",  "deepseek-chat")
MODELER_MODEL   = os.getenv("MODELER_MODEL",  "deepseek-chat")
CODER_MODEL     = os.getenv("CODER_MODEL",    "deepseek-chat")
WRITER_MODEL    = os.getenv("WRITER_MODEL",   "deepseek-chat")

# 支持视觉输入的模型列表（或前缀），用于运行时判断是否走多模态路径
MULTIMODAL_MODELS = {
    "gpt-4o",
    "gpt-4o-mini",
    "claude-sonnet-4-20250514",
}

_MULTIMODAL_PREFIXES = (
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
)


def is_model_multimodal(model_name: str | None) -> bool:
    name = (model_name or "").strip()
    lower = name.lower()
    return name in MULTIMODAL_MODELS or lower.startswith(_MULTIMODAL_PREFIXES)


def writer_is_multimodal() -> bool:
    return is_model_multimodal(WRITER_MODEL)


# ── API 密钥 ──────────────────────────────────────────────────────
DEEPSEEK_API_KEY  = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY")     # 可选，用于 gpt-4o
TAVILY_API_KEY    = os.getenv("TAVILY_API_KEY")


# ── RAG 参数 ───────────────────────────────────────────────────────
# 优先读环境变量，未设置则使用项目根目录下的默认路径
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", _root("rag", "chroma_store"))
PROBLEMS_DIR       = os.getenv("PROBLEMS_DIR",        _root("data", "problems"))
PAPERS_DIR         = os.getenv("PAPERS_DIR",          _root("data", "papers"))
BM25_INDEX_PATH    = os.getenv("BM25_INDEX_PATH",     _root("rag", "bm25_index.pkl"))

RAG_TOP_K      = int(os.getenv("RAG_TOP_K",      "5"))
RAG_THRESHOLD  = float(os.getenv("RAG_THRESHOLD", "0.45"))
BM25_RRF_K     = int(os.getenv("BM25_RRF_K",     "60"))

# 中文语义嵌入模型（可通过环境变量 EMBED_MODEL 覆盖）
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")


# ── Coder Agent 参数 ──────────────────────────────────────────────
MAX_RETRY        = int(os.getenv("MAX_RETRY",        "3"))
EXECUTOR_TIMEOUT = int(os.getenv("EXECUTOR_TIMEOUT", "60"))  # 秒，建议不超过 120
TMP_DIR          = os.getenv("TMP_DIR",         _root("tmp"))
MCP_SERVER_PATH  = os.getenv("MCP_SERVER_PATH", _root("mcp_server.py"))