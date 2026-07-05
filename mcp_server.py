"""
mcp_server.py — MathAgent MCP Server

暴露三个工具供 Coder Agent 调用：
  - python_executor:  在受控沙箱中执行 Python 代码
  - plot_generator:   执行 matplotlib 代码，返回 base64 图片 + 文字描述
  - web_search:       调用 Tavily API 检索实时信息

运行方式（通常由 langchain-mcp-adapters 自动启动，也可手动测试）：
  python mcp_server.py
"""

import base64
import io
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
from pathlib import Path

# 项目根目录
ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
import config

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("MathAgent Tools")


# ══════════════════════════════════════════════════════════════════
# 工具 1：python_executor

@mcp.tool()
def python_executor(code: str, session_id: str = "default") -> dict:
    """
    在隔离子进程中执行 Python 代码，返回运行结果。

    Args:
        code:       要执行的 Python 代码字符串
        session_id: 会话 ID，决定临时文件写入的目录（./tmp/session_{id}/）

    Returns:
        {
            "stdout":     标准输出内容,
            "stderr":     错误输出内容,
            "success":    是否成功（无异常且无 stderr）,
            "elapsed_ms": 执行耗时毫秒数,
            "tmp_dir":    本次可写入的临时目录路径
        }
    """
    import time

    # ── 建立受控临时目录 ───────────────────────────────────────────
    tmp_dir = _ensure_tmp_dir(session_id)

    # ── 注入沙箱前置代码 ──────────────────────────────────────────
    # 1. 把临时目录注入为 TMP_DIR 变量，代码可以用它写文件
    # 2. 拦截危险的文件写入路径
    sandbox_prefix = textwrap.dedent(f"""
import os as _os
import sys as _sys

# 受控目录：代码只允许写入此路径
TMP_DIR = r"{tmp_dir}"
_os.makedirs(TMP_DIR, exist_ok=True)

# 拦截 open()，禁止写入 TMP_DIR 以外的路径
_original_open = open
def open(file, mode="r", *args, **kwargs):
    # 强制默认使用 utf-8 编码，除非是二进制模式 'b' 或用户已指定编码
    if "encoding" not in kwargs and "b" not in mode:
        kwargs["encoding"] = "utf-8"
        
    if isinstance(file, str) and any(m in mode for m in ("w", "a", "x")):
        abs_file = _os.path.abspath(file)
        abs_tmp  = _os.path.abspath(TMP_DIR)
        if not abs_file.startswith(abs_tmp):
            raise PermissionError(
                f"沙箱限制：只允许写入 {{TMP_DIR}}，拒绝写入 {{file}}"
            )
    return _original_open(file, mode, *args, **kwargs)
import builtins as _builtins
_builtins.open = open

# 禁止网络访问（覆盖 socket）
import socket as _socket
_original_socket = _socket.socket
class _BlockedSocket(_socket.socket):
    def connect(self, *a, **kw):
        raise PermissionError("沙箱限制：代码执行环境禁止网络访问")
_socket.socket = _BlockedSocket
""")

    full_code = sandbox_prefix + "\n" + code

    # ── 写入临时脚本文件执行 ──────────────────────────────────────
    start = time.time()
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(full_code)
            script_path = f.name

        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=config.EXECUTOR_TIMEOUT,
            cwd=str(ROOT),
        )
        stdout  = result.stdout.strip()
        stderr  = result.stderr.strip()
        success = result.returncode == 0 and not stderr

    except subprocess.TimeoutExpired:
        stdout  = ""
        stderr  = f"执行超时（超过 {config.EXECUTOR_TIMEOUT} 秒）"
        success = False
    except Exception as e:
        stdout  = ""
        stderr  = f"执行器内部错误：{e}"
        success = False
    finally:
        try:
            os.unlink(script_path)
        except Exception:
            pass

    elapsed_ms = int((time.time() - start) * 1000)

    return {
        "stdout":     stdout,
        "stderr":     stderr,
        "success":    success,
        "elapsed_ms": elapsed_ms,
        "tmp_dir":    tmp_dir,
    }


# ══════════════════════════════════════════════════════════════════
# 工具 2：plot_generator

@mcp.tool()
def plot_generator(code: str, session_id: str = "default") -> dict:
    """
    执行 matplotlib 绘图代码，返回 base64 图片和文字描述。

    Args:
        code:       matplotlib 绘图代码（不需要包含 plt.show()）
        session_id: 会话 ID

    Returns:
        {
            "image_base64":    PNG 图片的 base64 编码字符串,
            "plot_description": 图表内容的文字描述（由 LLM 生成）,
            "format":          "png",
            "success":         是否成功,
            "stderr":          错误信息（成功时为空）
        }
    """
    tmp_dir = _ensure_tmp_dir(session_id)

    # ── 注入图片捕获代码 ──────────────────────────────────────────
    capture_code = textwrap.dedent(f"""
import matplotlib
matplotlib.use("Agg")   # 非交互后端，不弹窗
import matplotlib.pyplot as plt
import base64, io, os

TMP_DIR = r"{tmp_dir}"
os.makedirs(TMP_DIR, exist_ok=True)

# ── 用户绘图代码 ──────────────────────────────────────────────────
{code}
# ── 捕获图片到 BytesIO ────────────────────────────────────────────
_buf = io.BytesIO()
plt.savefig(_buf, format="png", dpi=150, bbox_inches="tight")
plt.close("all")
_buf.seek(0)
_b64 = base64.b64encode(_buf.read()).decode("utf-8")
print("PLOT_BASE64_START")
print(_b64)
print("PLOT_BASE64_END")
""")

    # 复用 python_executor 的沙箱机制执行绘图代码
    # 注意：这里直接用 subprocess，不套沙箱前缀（matplotlib 需要正常文件访问）
    import time
    start = time.time()

    script_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(capture_code)
            script_path = f.name

        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            encoding="utf-8",
            text=True,
            timeout=config.EXECUTOR_TIMEOUT,
            cwd=str(ROOT),
        )
        stderr = result.stderr.strip()

        # 从 stdout 提取 base64
        image_b64 = _extract_b64(result.stdout)

        if not image_b64:
            return {
                "image_base64":     "",
                "plot_description": "",
                "format":           "png",
                "success":          False,
                "stderr":           stderr or "未能捕获图片输出，请检查绘图代码",
            }

    except subprocess.TimeoutExpired:
        return {
            "image_base64":     "",
            "plot_description": "",
            "format":           "png",
            "success":          False,
            "stderr":           f"绘图超时（超过 {config.EXECUTOR_TIMEOUT} 秒）",
        }
    except Exception as e:
        return {
            "image_base64":     "",
            "plot_description": "",
            "format":           "png",
            "success":          False,
            "stderr":           f"绘图执行错误：{e}",
        }
    finally:
        if script_path:  # ← 改成有条件删除
            try:
                os.unlink(script_path)
            except Exception:
                pass

    # ── 生成图表文字描述（调用 LLM）──────────────────────────────
    plot_description = _generate_plot_description(code)

    return {
        "image_base64":     image_b64,
        "plot_description": plot_description,
        "format":           "png",
        "success":          True,
        "stderr":           "",
    }


def _extract_b64(stdout: str) -> str:
    """从 stdout 中提取 PLOT_BASE64_START/END 之间的内容"""
    lines  = stdout.split("\n")
    in_b64 = False
    parts  = []
    for line in lines:
        if line.strip() == "PLOT_BASE64_START":
            in_b64 = True
            continue
        if line.strip() == "PLOT_BASE64_END":
            break
        if in_b64:
            parts.append(line.strip())
    return "".join(parts)


def _generate_plot_description(plot_code: str) -> str:
    """
    调用 DeepSeek 根据绘图代码生成图表文字描述。
    降级：若 API 调用失败，返回空字符串（不阻断主流程）。
    """
    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,
        )
        prompt = (
            "以下是一段 matplotlib 绘图代码，请用 1-2 句话描述这张图表展示的内容，"
            "重点说明数据趋势、峰值、关键转折点等信息。不要描述代码本身，只描述图表内容。\n\n"
            f"```python\n{plot_code}\n```"
        )
        resp = client.chat.completions.create(
            model=config.CODER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        # 描述生成失败不影响图片返回
        return f"（图表描述生成失败：{e}）"


# ══════════════════════════════════════════════════════════════════
# 工具 3：web_search

@mcp.tool()
def web_search(query: str, max_results: int = 3) -> dict:
    """
    调用 Tavily API 检索与赛题相关的背景资料或实时数据。

    Args:
        query:       搜索关键词
        max_results: 返回结果数量（最多 3 条）

    Returns:
        {
            "results": [
                {"title": ..., "url": ..., "snippet": ...},
                ...
            ],
            "success": bool,
            "error":   错误信息（成功时为空）
        }
    """
    max_results = min(max_results, 3)  # 强制上限 3 条

    if not config.TAVILY_API_KEY:
        return {
            "results": [],
            "success": False,
            "error":   "TAVILY_API_KEY 未配置，请在 .env 文件中添加",
        }

    try:
        from tavily import TavilyClient
        client  = TavilyClient(api_key=config.TAVILY_API_KEY)
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth="basic",
        )
        results = [
            {
                "title":   r.get("title", ""),
                "url":     r.get("url", ""),
                "snippet": r.get("content", "")[:300],  # 截断避免上下文过长
            }
            for r in response.get("results", [])
        ]
        return {"results": results, "success": True, "error": ""}

    except Exception as e:
        return {
            "results": [],
            "success": False,
            "error":   f"Tavily 搜索失败：{e}",
        }


# ══════════════════════════════════════════════════════════════════
# 工具辅助函数

def _ensure_tmp_dir(session_id: str) -> str:
    """
    创建并返回本次会话的受控临时目录路径。
    格式：{TMP_DIR}/session_{session_id}/
    """
    # 防止路径穿越攻击（如 session_id = "../../etc"）
    safe_id  = "".join(c for c in session_id if c.isalnum() or c in "-_")
    tmp_path = Path(config.TMP_DIR) / f"session_{safe_id}"
    tmp_path.mkdir(parents=True, exist_ok=True)
    return str(tmp_path)


def cleanup_session(session_id: str):
    """
    清理会话临时目录，由 Orchestrator 在任务结束后调用。
    （MCP Server 不主动调用，由外部触发）
    """
    import shutil
    safe_id  = "".join(c for c in session_id if c.isalnum() or c in "-_")
    tmp_path = Path(config.TMP_DIR) / f"session_{safe_id}"
    if tmp_path.exists():
        shutil.rmtree(tmp_path, ignore_errors=True)


# ══════════════════════════════════════════════════════════════════
# 启动入口

if __name__ == "__main__":
    # stdio 模式：由 langchain-mcp-adapters 通过子进程启动
    # 若需切换到 HTTP 模式：mcp.run(transport="sse")
    mcp.run(transport="stdio")
