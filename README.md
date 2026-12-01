<div align="center">

# 📐 MathAgent Studio · 数学建模多智能体协作工作台

**面向 CUMCM（全国大学生数学建模竞赛）与 MCM/ICM（美国大学生数学建模竞赛）的开源全栈 AI 建模平台**

**赛题理解 → 混合 RAG 建模 → 沙箱求解与调参 → 双栏 KaTeX 论文与 LaTeX 三线表一键交付**

[简体中文](README.md) · [English (MCM/ICM Edition)](README_EN.md) · [🌐 在线零配置 Demo 预览](https://wknn-bfb.github.io/MathAgent/)

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-15-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.3.21-FF6B00)](https://github.com/langchain-ai/langgraph)
[![Docker](https://img.shields.io/badge/Docker-Compose_Ready-2496ED?logo=docker&logoColor=white)](#docker-一键启动推荐实战)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)

</div>

---

## 🎯 为什么做 MathAgent？

无论是在 **CUMCM 72 小时**还是 **MCM/ICM 96 小时**的真实赛场上，团队最消耗精力的往往不是“写不出一句话”，而是：**拆题漏约束、检索文献慢、代码跑出 NaN 或违背约束却不自知、最后两小时折腾 LaTeX 三线表和 Word 排版**。

**MathAgent Studio** 不是一个“输入题目直接盲盒吐论文”的玩具，而是一套**可暂停、可改表、可就地改代码秒级重跑、双模板直接出 `.tex` / `.docx`** 的竞赛级人机协同工作台：

| 核心痛点 | MathAgent Studio 解决方案 |
| :--- | :--- |
| **不想先填 Key / 先看真实效果** | 内置 **零配置全流程 Demo**（国赛 2023A + 美赛冷链选址完整产物与高精度图表），支持静态部署到 **GitHub Pages / Vercel** 免费在线围观 |
| **国赛 + 美赛双战场** | 一键切换 **国赛 CUMCM 中文 (`ctexart`)** 与 **美赛 MCM/ICM 英文 (`article`)** 论文写作与导出模板 |
| **大模型写的代码不敢直接交** | MCP 安全沙箱隔离执行 + **代码区直接修改并免 LLM 秒级重跑** + `[校验]` **约束条件逐条自动验算** |
| **Word / Overleaf 最后排版崩溃** | 自动将符号表与数据表转为 LaTeX **`booktabs` 三线表** + `\label/\ref` 图表引用，一键打包 `paper.md + paper.tex + paper.docx + figures/*.png` |
| **模型贵 / 隐私顾虑** | **BYOK 浏览器直管密钥**（支持 DeepSeek / OpenAI / Anthropic / 阿里百炼 Qwen / 智谱 / 本地 Ollama / 中转站），按 Agent 混搭模型，服务端 SQLite **永不落盘明文 Key** |
| **Windows 配环境太麻烦** | 提供 **`docker compose up --build`** 一键启动全栈，内置预构建 ChromaDB + BM25 中文知识库 |

---

## ⚡ 两种使用方式：在线只读 Demo vs 本地完整版

### 方式一：Docker 一键启动完整版（🎯 推荐实际参赛使用）

适合所有参赛队伍在自己电脑 / 服务器一键拉起（无需手工配置 Python / PyTorch / Node.js 环境，API Key 与赛题数据全部留在本地）：

```bash
git clone https://github.com/wknn-bfb/MathAgent.git
cd MathAgent
docker compose up --build
```

启动后浏览器打开：**`http://127.0.0.1:3000`**（后端 FastAPI Swagger 文档：`http://127.0.0.1:8000/docs`）。

### 方式二：零配置公网只读展示版（GitHub Pages / Vercel）

如果你希望部署一个**无需服务器、零运维成本、零安全风险**的公开 Showcase 网页供团队成员预览或社区体验，本仓库已内置纯前端静态导出支持：

- **GitHub Pages 自动构建**：仓库包含 [`.github/workflows/pages-demo.yml`](.github/workflows/pages-demo.yml)，在仓库 Settings → Pages 中将 Source 设为 **GitHub Actions** 即可自动生成静态预览站；
- **Vercel 一键部署**：Root Directory 选择 `frontend`，环境变量配置 `NEXT_PUBLIC_STATIC_DEMO=true`，Build Command 使用默认 `npm run build`，Output Directory 填 `out` 即可。

> 注：公网只读 Demo 仅展示预置的国赛 & 美赛完整跑通案例（支持切章节、看 KaTeX 公式、看源码与图表、下载示例 `.md`/`.tex`）；涉及运行自定义 Python 沙箱的完整建模能力请使用本地 Docker 或源码启动，避免公网沙箱安全风险。

---

## 🏗 系统架构

```
赛题文本 / PDF / CSV / XLSX / MAT
               │
               ▼
┌────────────────────────────────────────────────────────┐
│           FastAPI + SQLite + SSE 事件总线               │
│   (Auto 全自动 · 逐步审阅暂停 · 秒级安全中止 · 方案克隆) │
└────┬─────────────────────┬────────────────────┬────────┘
     │                     │                    │
     ▼                     ▼                    ▼
┌──────────┐        ┌──────────┐        ┌────────────────┐
│ Analyst  │        │ Modeler  │        │ Coder (ReAct)  │
│ 小问拆解 │        │ Hybrid   │        │ MCP 安全沙箱   │
│ 赛题 RAG │        │ 论文 RAG │        │ 跨小问参数传递 │
│ 约束表格 │        │ + Tavily │        │ 就地微调秒重跑 │
└────┬─────┘        └────┬─────┘        │ 约束逐条验算   │
     │                   │              └───────┬────────┘
     └───────────────────┼──────────────────────┘
                         ▼
          ┌──────────────────────────────┐
          │   Writer Agent (双模板引擎)   │
          │  CUMCM 中文  /  MCM 英文     │
          │  多模态直读图表 / 纯文本降级  │
          └──────────────┬───────────────┘
                         ▼
          ┌──────────────────────────────┐
          │  Next.js Studio (4 阶段交互)  │
          │  KaTeX 双栏写作 · Zip 打包导出 │
          └──────────────────────────────┘
```

---

## 📊 自带历年真题与预构建 RAG 知识库

**开箱即用**：仓库直接附带 **2015–2024 共 10 年、45 道 CUMCM 完整真题 PDF**（位于 `data/problems/`）以及预构建好的 **ChromaDB (`BAAI/bge-small-zh-v1.5`) + Jieba 领域分词 BM25** 混合检索索引（首次运行离线优先加载本地缓存）。

| 年份 | A 题 | B 题 | C 题 | D 题 | E 题 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 2015–2018 | ✅ | ✅ | ✅ | ✅ | — |
| 2019–2024 | ✅ | ✅ | ✅ | ✅ | ✅ |

---

## 🛠 本地源码启动（开发者）

### 环境要求
- Python **3.10+**
- Node.js **18+**

### 安装与启动

```bash
git clone https://github.com/wknn-bfb/MathAgent.git
cd MathAgent

pip install -r requirements.txt
cd frontend && npm install && cd ..

python start.py
```

Windows PowerShell 用户也可直接运行 `./scripts/dev.ps1`。启动后访问 `http://127.0.0.1:3000`。

### BYOK 模型配置推荐（性价比 & 冲击奖项混搭）

点击页面右上角 **「配置 API Key」**，支持为不同 Agent 混搭模型：
- **性价比推荐**：`Analyst / Modeler / Coder` 使用 `deepseek-chat`（或 `qwen-plus`），`Writer` 使用支持视觉的 `gpt-4o` / `qwen-vl-max` / `claude-sonnet-4-20250514`，让 Writer 自动读图撰写分析；
- **纯本地离线**：选择 `Ollama` 模板接入本地模型（如 `qwen2.5:14b`）；
- **联网增强**：可选填入 `Tavily API Key`，为 Modeler 补充实时最新文献方法。

---

## 📁 目录结构

```
MathAgent/
├── config.py                  # 全局配置（路径、默认模型、多模态判定）
├── mcp_server.py              # MCP 隔离沙箱工具（python_executor / plot_generator / web_search）
├── start.py                   # 前后端一键启动脚本（FastAPI + Next.js）
├── docker-compose.yml         # 容器化一键编排
├── Dockerfile.backend / Dockerfile.frontend
│
├── agents/                    # 四阶段智能体（Analyst / Modeler / Coder / Writer）
├── graph/pipeline.py          # LangGraph 状态机（断点续跑、逐步暂停、秒级安全中止）
├── rag/                       # Jieba 领域分词 + ChromaDB + BM25 + RRF 混合检索
├── api/                       # FastAPI REST + SSE 接口、SQLite 持久化、Demo 快照与样例
├── utils/                     # BYOK 模型工厂、PDF/CSV/XLSX/MAT EDA、booktabs 学术导出器
├── frontend/                  # Next.js + TypeScript + Tailwind v4 + KaTeX 工作台
├── data/problems/             # 2015–2024 年 45 道 CUMCM 真题 PDF
└── tests/                     # 53 项自动化单元测试与端到端 HTTP 回归测试
```

---

## 🧪 运行测试

```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## 📄 开源协议与致谢

本项目基于 [MIT License](LICENSE) 开源。如果 **MathAgent** 在你的国赛 / 美赛备赛或研究中帮上了忙，欢迎点一颗 **⭐ Star** 支持我们继续迭代！
