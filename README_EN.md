<div align="center">

# 📐 MathAgent Studio

### Multi-Agent Mathematical Modeling Workbench for **MCM/ICM** &amp; **CUMCM**

> **Problem Decomposition → Hybrid RAG Modeling → Sandboxed Solving &amp; Live Code Tuning → Dual-Pane KaTeX &amp; LaTeX `booktabs` Export**

<p>
  <a href="https://wknn-bfb.github.io/MathAgent/"><strong>🌐 Live Zero-Config Demo</strong></a>
  ·
  <a href="README.md"><strong>📖 简体中文 README</strong></a>
  ·
  <a href="#-quick-start"><strong>🐳 Docker One-Click</strong></a>
  ·
  <a href="#-2026-byok-model-guide"><strong>🤖 Model Recommendations</strong></a>
</p>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-15-111827?style=flat-square&logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.3.21-FF6B00?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![Docker](https://img.shields.io/badge/Docker-Compose_Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](#option-1-full-interactive-stack-via-docker-recommended)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)

</div>

---

## ✨ Why MathAgent Studio?

During a 72-hour CUMCM or 96-hour MCM/ICM sprint, generic LLM wrappers fail in predictable ways: missed constraints, fabricated numbers, broken scripts, and last-hour LaTeX formatting headaches. **MathAgent Studio** is engineered as a **human-in-the-loop modeling cockpit**:

| Contest Challenge | How MathAgent Studio Solves It |
| :--- | :--- |
| **Dual Contest Formats** | Toggle seamlessly between **MCM/ICM English (`article` + `booktabs`)** and **CUMCM Chinese (`ctexart`)**, exporting `paper.md`, `paper.tex`, `paper.docx`, and `figures/*.png` in one `.zip`. |
| **Trustworthy Sandboxed Code** | Isolated MCP Python sandbox with **in-browser code editing &amp; instant no-LLM re-execution**, plus parsed `[Constraint]` verification badges to catch constraint violations automatically. |
| **BYOK Privacy &amp; Mix-and-Match** | Configure `Provider`, `Base URL`, `API Key`, and `Model` per agent (`DeepSeek`, `OpenAI`, `Claude`, `Qwen`, `GLM`, `Ollama`, or custom gateways). Keys live only in browser `localStorage`. |
| **Step-by-Step Control** | Pause at any stage to edit objectives, constraints, variable lists, or model cards, rerun individual sub-questions, or abort stalled jobs cleanly. |
| **Zero-Config Static Showcase** | Ships with pre-computed CUMCM &amp; MCM/ICM end-to-end demo snapshots (with real Matplotlib plots &amp; KaTeX formulas) for safe static preview on **GitHub Pages / Vercel**. |

---

## 🚀 Quick Start

### Option 1: Full Interactive Stack via Docker (Recommended)

Launch FastAPI (`:8000`) + Next.js (`:3000`) + pre-built ChromaDB/BM25 indexes locally with all API keys and contest files kept strictly on your machine:

```bash
git clone https://github.com/wknn-bfb/MathAgent.git
cd MathAgent
docker compose up --build
```

Open **`http://127.0.0.1:3000`** and configure your API key via the top-right BYOK drawer.

### Option 2: Live Static Demo (No API Key Required)

Explore full solved **MCM Cold-Chain Location** &amp; **CUMCM 2023A Heliostat** sessions right in your browser:

👉 **[https://wknn-bfb.github.io/MathAgent/](https://wknn-bfb.github.io/MathAgent/)**

<details>
<summary>🛠️ Host your own static Demo or run from source</summary>

- **GitHub Pages**: Enable `GitHub Actions` under `Settings → Pages → Source`; [`.github/workflows/pages-demo.yml`](.github/workflows/pages-demo.yml) builds with `NEXT_PUBLIC_STATIC_DEMO=true`.
- **Vercel**: Set Root Directory to `frontend`, Env `NEXT_PUBLIC_STATIC_DEMO=true`, and Output Directory to `out`.
- **Local Developer Mode** (Python 3.10+ &amp; Node.js 18+):
  ```bash
  pip install -r requirements.txt
  cd frontend && npm install && cd ..
  python start.py
  ```

</details>

---

## 🤖 2026 BYOK Model Guide

Mix and match different models per agent inside the BYOK drawer (multimodal Writer models automatically inspect generated Matplotlib figures directly):

| Profile | `Analyst` &amp; `Modeler` | `Coder` | `Writer` (Vision-Enabled) |
| :--- | :--- | :--- | :--- |
| **💰 Best Value** | `deepseek-flash` | `deepseek-v4-pro` | `deepseek-flash` / `qwen3.8-omni-flash` |
| **🏆 Flagship Contest** | `gpt-6.2-sol` / `deepseek-v4-pro` | `claude-sonnet-5-5` / `gpt-6.2-astra` | `claude-opus-5-5` / `gpt-6.1-terra` |
| **🏠 Local / Offline** | Ollama `qwen3.8:27b` | Ollama `qwen3.8:27b` | Ollama `qwen3.8:27b` (text mode) |

| Provider | Base URL | Current Model IDs |
| :--- | :--- | :--- |
| **DeepSeek** | `https://api.deepseek.com/v1` | `deepseek-flash`, `deepseek-v4-pro` |
| **OpenAI** | `https://api.openai.com/v1` | `gpt-6.2-sol`, `gpt-6.2-astra`, `gpt-6.1-terra`, `gpt-6-luna` |
| **Anthropic** | `https://api.anthropic.com` | `claude-sonnet-5-5`, `claude-opus-5-5`, `claude-fable-5-2`, `claude-haiku-5-5` |
| **Qwen (DashScope)** | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen4-max`, `qwen3.7-plus`, `qwen3.8-flash`, `qwen3.8-omni-flash` |
| **Zhipu GLM** | `https://open.bigmodel.cn/api/paas/v4` | `glm-5.3`, `glm-5.3-Flash`, `glm-5`, `glm-4.7-flash` |
| **Google Gemini** | OpenAI-compatible gateway | `gemini-3.8-flash`, `gemini-3-pro`, `gemini-3.1-pro-preview` |

---

## 🏗 Architecture

```text
Problem / PDF / CSV / XLSX / MAT
               │
               ▼
┌─────────────────────────────────────────────────────────────┐
│              FastAPI + SQLite + SSE Event Bus               │
│   (Auto Mode · Step-by-Step Gate · Instant Cancel · Clone)  │
└────┬───────────────────────┬───────────────────────┬────────┘
     │                       │                       │
     ▼                       ▼                       ▼
┌──────────┐          ┌──────────┐          ┌─────────────────┐
│ Analyst  │          │ Modeler  │          │  Coder (ReAct)  │
│ Sub-tasks│          │ Hybrid   │          │  MCP Sandbox    │
│ Prob RAG │          │ Paper RAG│          │  Live Re-Run    │
│ Table UI │          │ + Tavily │          │  Checks & Plots │
└────┬─────┘          └────┬─────┘          └────────┬────────┘
     │                     │                         │
     └─────────────────────┼─────────────────────────┘
                           ▼
            ┌──────────────────────────────┐
            │   Writer Agent (Dual-Mode)   │
            │  MCM English / CUMCM Chinese │
            │  Vision-Enabled / Text-Only  │
            └──────────────┬───────────────┘
                           ▼
            ┌──────────────────────────────┐
            │   Next.js Studio (4 Stages)  │
            │  Dual-Pane KaTeX · Zip Bundle│
            └──────────────────────────────┘
```

---

## 🧪 Tests &amp; License

```bash
python -m unittest discover -s tests -p "test_*.py"
```

Released under the [MIT License](LICENSE). If **MathAgent Studio** saves your team valuable competition hours, a **⭐ Star** helps others discover it!
