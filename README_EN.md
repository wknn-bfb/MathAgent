<div align="center">

# 📐 MathAgent Studio — Multi-Agent Mathematical Modeling Workbench

**Open-source AI Workbench Built for MCM/ICM & CUMCM Competitions**

**Problem Decomposition → Hybrid RAG Modeling → Sandboxed Solving & Live Tuning → Dual-Pane KaTeX & LaTeX `booktabs` Export**

[English](README_EN.md) · [简体中文](README.md) · [🌐 Live Zero-Config Demo](https://wknn-bfb.github.io/MathAgent/)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-15-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.3.21-FF6B00)](https://github.com/langchain-ai/langgraph)
[![Docker](https://img.shields.io/badge/Docker-Compose_Ready-2496ED?logo=docker&logoColor=white)](#option-1-full-interactive-stack-with-docker-recommended-for-teams)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)

</div>

---

## ✨ Key Highlights

- **🏆 Built for Real MCM/ICM & CUMCM Contests** — Switch cleanly between **MCM/ICM English (`article` + `booktabs`)** and **CUMCM Chinese (`ctexart`)** paper templates, exporting a ready-to-compile `.zip` containing `paper.md`, `paper.tex`, `paper.docx`, and `figures/*.png`.
- **🛡️ Trustworthy Sandboxed Solver + Live Code Re-Run** — Edit generated Python/SciPy/Matplotlib code directly in the browser and re-run it inside the isolated MCP sandbox in seconds **without re-calling the LLM**, complete with parsed `[Constraint]` verification checks.
- **🔍 Hybrid RAG + Real-Time Web Augmentation** — Combines dense embeddings (`BAAI/bge-small-zh-v1.5` with offline cache resolution), domain-tuned BM25 + RRF fusion over 45 bundled past CUMCM problems (`data/problems/`), and optional Tavily web search.
- **🔑 BYOK Privacy-First Design** — Configure `Provider`, `Base URL`, `API Key`, and `Model` per agent (`OpenAI`, `Anthropic`, `DeepSeek`, `Qwen`, `GLM`, `Ollama`, or custom gateways). Keys stay in your browser `localStorage` and are never written in plaintext to SQLite.
- **🎛️ Step-by-Step Control & Instant Cancellation** — Pause between every stage to edit objectives, constraints, variable definitions, or model priority cards; safely abort stalled runs at any time.
- **👀 Zero-Config Static Showcase Mode** — Includes pre-computed CUMCM & MCM/ICM end-to-end demo sessions with real Matplotlib charts and KaTeX manuscripts so anyone can explore the UI on **GitHub Pages / Vercel** without API keys or a backend server.

---

## 🚀 Quick Start

### Option 1: Full Interactive Stack with Docker (Recommended for Teams)

Runs FastAPI (`:8000`) + Next.js (`:3000`) + pre-built ChromaDB/BM25 indexes in one command with all keys and contest files kept strictly local:

```bash
git clone https://github.com/wknn-bfb/MathAgent.git
cd MathAgent
docker compose up --build
```

Open **`http://127.0.0.1:3000`**, click **「配置 API Key」** (BYOK Settings) in the top-right corner, and test your endpoint.

### Option 2: Zero-Cost Static Showcase Demo (GitHub Pages / Vercel)

To publish a safe, read-only interactive preview (no public Python sandbox exposure, zero server costs):
- **GitHub Pages**: Enable **GitHub Actions** under Repository Settings → Pages; [`.github/workflows/pages-demo.yml`](.github/workflows/pages-demo.yml) builds with `NEXT_PUBLIC_STATIC_DEMO=true`.
- **Vercel**: Set Root Directory to `frontend`, Env `NEXT_PUBLIC_STATIC_DEMO=true`, and Output Directory to `out`.

### Option 3: Local Developer Setup

```bash
pip install -r requirements.txt
cd frontend && npm install && cd ..
python start.py
```

---

## 🧪 Verification

```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## 📄 License

Released under the [MIT License](LICENSE). If MathAgent helps your modeling team save precious contest hours, a **⭐ Star** is greatly appreciated!
