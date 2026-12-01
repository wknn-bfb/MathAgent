"""
start.py — Unified launcher for MathAgent Studio (FastAPI + Next.js).

Usage:
    python start.py                  # Dev mode: FastAPI (:8000) + Next.js (:3000)
    python start.py --mode prod      # Prod mode: builds Next.js if needed & runs `next start`
    python start.py --api-only       # Backend API server only
    python start.py --ui-only        # Frontend Next.js server only
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"


def configure_runtime_env(api_port: int = 8000) -> dict[str, str]:
    """Build subprocess environment with localhost proxy bypass and repo-local npm cache."""
    env = os.environ.copy()

    # Prevent local HTTP proxies (e.g., 127.0.0.1:7897) from hijacking localhost traffic
    for key in ("NO_PROXY", "no_proxy"):
        cur = env.get(key, "")
        items = [x.strip() for x in cur.split(",") if x.strip()]
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in items:
                items.append(host)
        env[key] = ",".join(items)

    npm_cache = ROOT_DIR / "tmp" / "npm-cache"
    npm_cache.mkdir(parents=True, exist_ok=True)
    env.setdefault("npm_config_cache", str(npm_cache))
    env["MATHAGENT_API_ORIGIN"] = f"http://127.0.0.1:{api_port}"
    env.setdefault("ANONYMIZED_TELEMETRY", "False")

    # Use offline HF cache immediately if embedding snapshot is already downloaded
    try:
        from huggingface_hub import snapshot_download
        import config as _cfg

        snap = snapshot_download(_cfg.EMBED_MODEL, local_files_only=True)
        if snap and Path(snap).exists():
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")
    except Exception:
        pass
    return env


def resolve_npm_executable() -> str:
    """Resolve `npm.cmd` on Windows or `npm` on POSIX."""
    if os.name == "nt":
        for candidate in ("npm.cmd", "npm"):
            found = shutil.which(candidate)
            if found:
                return found
    else:
        found = shutil.which("npm")
        if found:
            return found
    raise FileNotFoundError("未找到 Node.js / npm，请先安装 Node.js (>=18) 并确保其在 PATH 中。")


def wait_for_http(url: str, timeout: float = 25.0) -> bool:
    deadline = time.time() + timeout
    # Bypass system proxy explicitly for local health probes
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.time() < deadline:
        try:
            with opener.open(url, timeout=1.5) as resp:
                if 200 <= resp.status < 500:
                    return True
        except Exception:
            time.sleep(0.35)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MathAgent Studio unified launcher")
    parser.add_argument("--api-port", type=int, default=8000, help="FastAPI port (default: 8000)")
    parser.add_argument("--ui-port", type=int, default=3000, help="Next.js port (default: 3000)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--mode", choices=("dev", "prod"), default="dev", help="Frontend mode")
    parser.add_argument("--api-only", action="store_true", help="Launch FastAPI backend only")
    parser.add_argument("--ui-only", action="store_true", help="Launch Next.js frontend only")
    args = parser.parse_args(argv)

    env = configure_runtime_env(api_port=args.api_port)
    procs: list[tuple[str, subprocess.Popen]] = []
    shutting_down = False

    def _shutdown(*_args) -> None:
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True
        print("\n[MathAgent] 正在停止服务...")
        for name, proc in reversed(procs):
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
                print(f"[MathAgent] 已停止 {name}")

    signal.signal(signal.SIGINT, _shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _shutdown)

    try:
        if not args.ui_only:
            api_cmd = [
                sys.executable,
                "-m",
                "uvicorn",
                "api.main:app",
                "--host",
                args.host,
                "--port",
                str(args.api_port),
            ]
            print(f"[MathAgent] 启动 FastAPI 后端: http://{args.host}:{args.api_port}")
            api_proc = subprocess.Popen(api_cmd, cwd=str(ROOT_DIR), env=env)
            procs.append(("FastAPI", api_proc))
            if wait_for_http(f"http://127.0.0.1:{args.api_port}/api/health", timeout=20.0):
                print(f"[MathAgent] ✅ 后端就绪: http://127.0.0.1:{args.api_port}/docs")
            else:
                print("[MathAgent] ⚠️ 后端健康检查超时，请检查端口占用或日志")

        if not args.api_only:
            if not (FRONTEND_DIR / "node_modules").exists():
                print("[MathAgent] 首次检测到缺少 frontend/node_modules，请先运行 npm install")
                return 1
            npm = resolve_npm_executable()
            if args.mode == "prod" and not (FRONTEND_DIR / ".next").exists():
                print("[MathAgent] 构建 Next.js 生产产物...")
                subprocess.run([npm, "run", "build"], cwd=str(FRONTEND_DIR), env=env, check=True)

            script = "start" if args.mode == "prod" else "dev"
            ui_cmd = [npm, "run", script, "--", "-p", str(args.ui_port), "-H", args.host]
            print(f"[MathAgent] 启动 Next.js 前端: http://{args.host}:{args.ui_port}")
            ui_proc = subprocess.Popen(ui_cmd, cwd=str(FRONTEND_DIR), env=env)
            procs.append(("Next.js", ui_proc))

        print("\n[MathAgent Studio] 服务已运行，按 Ctrl+C 退出。")
        while procs and not shutting_down:
            for name, proc in procs:
                code = proc.poll()
                if code is not None:
                    if shutting_down:
                        return 0
                    print(f"[MathAgent] {name} 进程已退出（code={code}）")
                    _shutdown()
                    return code
            time.sleep(0.5)
    except KeyboardInterrupt:
        _shutdown()
        return 0
    except Exception as exc:
        print(f"[MathAgent] 启动失败: {exc}")
        _shutdown()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
