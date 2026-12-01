# MathAgent · CUMCM 智能建模助手

> 面向全国大学生数学建模竞赛（CUMCM）的多智能体协同辅助系统，集成 LLM、混合检索增强生成（Hybrid RAG）及 MCP 沙箱执行环境，实现从**赛题解析 → 模型推荐 → 代码求解 → 论文写作**的全自动化管线。

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.3.21-orange.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135-009688.svg)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-15-black.svg)](https://nextjs.org/)

---

## 📊 历年赛题数据集

**本项目整理了 2015–2024 共 10 年、45 道全国大学生数学建模竞赛完整赛题（A–E 题），是目前 GitHub 上最完整的 CUMCM 历年真题合集之一。**

| 年份 | A 题 | B 题 | C 题 | D 题 | E 题 |
|------|------|------|------|------|------|
| 2015 | ✅ | ✅ | ✅ | ✅ | — |
| 2016 | ✅ | ✅ | ✅ | ✅ | — |
| 2017 | ✅ | ✅ | ✅ | ✅ | — |
| 2018 | ✅ | ✅ | ✅ | ✅ | — |
| 2019 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 2020 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 2021 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 2022 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 2023 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 2024 | ✅ | ✅ | ✅ | ✅ | ✅ |

> 所有赛题 PDF 位于 `data/problems/` 目录，文件名格式为 `{年份}{题号}.pdf`。无论是用来练习建模、做 RAG 检索，还是构建竞赛知识库，都可以直接使用。

---

## 🏗 系统架构

```
用户输入赛题文本
       │
       ▼
┌──────────────────────────────────────────────────┐
│          LangGraph Pipeline 状态机                │
│       (支持断点续跑 · 人工干预 · 降级容错)         │
└───┬──────────────┬──────────────┬────────────────┘
    │              │              │
    ▼              ▼              ▼
┌───────────┐ ┌───────────┐ ┌──────────────────────┐
│  Analyst  │ │  Modeler  │ │  Coder (ReAct)       │
│  赛题解析  │ │  模型推荐  │ │  代码执行 · 图表生成   │
│  问题拆解  │ │  方法选择  │ │  MCP 安全沙箱         │
│            │ │            │ │                      │
│  RAG      │ │  Hybrid   │ │  python_executor     │
│  赛题库    │ │  Search   │ │  plot_generator      │
│  Multi-   │ │  论文库    │ │  web_search          │
│  Query    │ │  RRF 融合  │ │                      │
└─────┬─────┘ └─────┬─────┘ └─────────┬────────────┘
      │             │                 │
      └─────────────┼─────────────────┘
                    ▼
         ┌─────────────────────────┐
         │     Writer Agent        │
         │  摘要 · 假设 · 结果分析  │
         │  多模态 / 纯文本双轨     │
         └───────────┬─────────────┘
                     ▼
         ┌──────────────────────────────────────┐
         │    FastAPI + Next.js Studio (v2.0)   │
         │  BYOK 密钥 · SSE 实时流 · SQLite 会话 │
         │  逐步审阅 · 单问重跑 · KaTeX 双栏交付 │
         └──────────────────────────────────────┘
```

---

## ✨ 核心特性

- **🤖 四阶段多智能体协同** — Analyst（赛题理解）→ Modeler（模型推荐）→ Coder（代码执行）→ Writer（论文生成），每个 Agent 可独立配置模型端点与协议
- **🔑 BYOK 运行时模型配置** — 前端支持用户自行填写 `Provider / Base URL / API Key / Model`（支持 DeepSeek、OpenAI、Anthropic、阿里百炼、智谱、Ollama 与自定义网关），并支持一键连通性测试；API Key 仅保存在浏览器 `localStorage`，服务端 SQLite 永不落盘明文凭证
- **🔍 中文分词 + 混合 RAG 检索** — `jieba` 数学建模领域词典分词 + `BAAI/bge-small-zh-v1.5` 向量检索 + BM25 关键词 + RRF 融合重排
- **🛡 MCP 安全沙箱 & 数值校验** — Coder Agent 在受限子进程沙箱执行 `python_executor` / `plot_generator` / `web_search`，支持跨小问变量传递、结果自检与单小问定向重跑
- **📈 逐步审阅 & 可交互工作台** — 支持 `Auto 全自动` / `逐步审阅 (Step-by-Step)` / 运行中安全中止（Stop）；可直接在结构化表格与模型卡片上修订并续跑；Writer 提供双栏 Markdown + KaTeX 实时预览与 `.zip`（`.md` + `.tex` + `.docx` + `figures/*.png`）一键打包下载

---

## 📁 项目结构

```
MathAgent/
├── config.py                  # 全局配置（路径、模型、参数）
├── mcp_server.py              # MCP 工具服务器（3 个工具）
├── requirements.txt           # Python 依赖
├── .env.example               # 环境变量模板
│
├── agents/                    # 四个 Agent 实现
│   ├── analyst.py             # 赛题分析 Agent
│   ├── modeler.py             # 建模推荐 Agent
│   ├── coder.py               # 代码生成 Agent（ReAct）
│   └── writer.py              # 论文写作 Agent
│
├── graph/
│   └── pipeline.py            # LangGraph 编排（状态机 + 降级容错）
│
├── rag/                       # 检索增强生成
│   ├── ingest.py              # PDF 解析、向量化入库、BM25 构建
│   ├── retriever.py           # 检索接口（向量/BM25/RRF/Multi-Query）
│   ├── chroma_store/          # ChromaDB 持久化向量库（已构建，开箱即用）
│   └── bm25_index.pkl         # BM25 索引文件（已构建）
│
├── api/                       # FastAPI 后端服务与 SQLite 会话存储
│   ├── main.py                # REST + SSE 接口（会话/上传/运行/导出）
│   ├── runner.py              # 后台线程编排与实时事件广播
│   ├── store.py               # SQLite 持久化与方案克隆
│   └── presets.py             # 内置 CUMCM 真题与 CSV 样例生成
│
├── frontend/                  # Next.js + TypeScript + Tailwind 前端
│   └── src/                   # BYOK 设置抽屉、四阶段编辑器、KaTeX 预览
│
├── utils/                     # 工具模块（LLM 工厂 / 数据加载 / 学术导出）
│   ├── llm_factory.py         # 运行时 BYOK 注入与真实 Token 统计
│   ├── data_loader.py         # PDF 文本提取与 CSV/XLSX/MAT EDA
│   └── exporter.py            # .md / .tex / .docx / figures 打包导出
│
├── app/
│   └── app.py                 # Gradio 传统版 Web 前端（保留兼容）
│
├── start.py                   # 前后端一键启动脚本（FastAPI + Next.js）
├── scripts/dev.ps1            # Windows PowerShell 启动脚本
│
├── tests/                     # 单元测试与 API/E2E 测试套件
│   ├── test_analyst.py
│   ├── test_modeler.py
│   ├── test_coder.py
│   ├── test_writer.py
│   ├── test_pipeline.py
│   ├── test_mcp.py
│   ├── test_retrieval.py
│   └── test_app.py
│
├── data/
│   ├── problems/              # 历年赛题 PDF（2015–2024，45 道）
│   └── papers/                # 优秀论文 PDF（因版权未包含，见数据说明）
│
└── docs/                      # 项目文档
    ├── 白皮书.md               # 系统设计与技术总结
    └── 项目报告.md             # 模块与函数级详细说明
```

---

## 🚀 快速开始

### 1. 环境要求

- Python **3.10+**
- Node.js **18+**（用于 Next.js 前端工作台）

### 2. 安装依赖

```bash
git clone https://github.com/wknn-bfb/MathAgent.git
cd MathAgent
pip install -r requirements.txt
cd frontend && npm install && cd ..
```

### 3. 启动 MathAgent Studio（推荐）

```bash
python start.py
```

Windows PowerShell 也可直接运行：

```powershell
.\scripts\dev.ps1
```

启动后访问 `http://127.0.0.1:3000` 打开 Next.js 工作台（FastAPI 后端运行在 `http://127.0.0.1:8000`）。

> 若仅需旧版 Gradio 界面，仍可运行 `python app/app.py`（默认 `http://127.0.0.1:7860`）。

### 4. 配置模型密钥（BYOK）与使用

1. 点击右上角 **「配置 API Key」**，选择服务商模板（DeepSeek / OpenAI / Anthropic / Qwen / GLM / Ollama / 自定义），填入 `Base URL`、`API Key` 与 `Model`，点击 **「测试默认连接」** 验证连通性（也可选在 `.env` 配置后端兜底环境变量）
2. 从左侧内置 CUMCM 样例库一键导入题干与示例 CSV，或粘贴题目、上传 `.pdf / .csv / .xlsx / .mat` 附件
3. 选择 **Auto 全自动** 或 **逐步审阅**，点击 **「开始建模」** 实时查看 SSE 终端、修订各阶段表格与模型卡片，并在 Writer 双栏预览后导出 `.zip` 学术交付包

---

## 🔄 Agent 流水线

### Analyst · 赛题分析
轻量 LLM 拆解子问题 → Multi-Query RAG 检索历年相似赛题 → 主 LLM 输出结构化分析（背景、约束、目标、关键变量、子问题列表）

### Modeler · 建模推荐
提取 Analyst 的目标与变量 → Hybrid Search（向量 + BM25 + RRF）检索优秀论文库 → LLM 推荐模型、假设、求解框架

### Coder · 代码求解
ReAct Agent 逐小问编写代码 → MCP 沙箱执行 `python_executor` / `plot_generator` / `web_search` → 自动调试（最多 3 次重试）→ 汇总数值结果与图表

### Writer · 论文写作
压缩上下文 → 多模态模式（图表直接传入 Claude）或纯文本降级 → 生成摘要（强制绑定模型名与数值）、建模假设、结果分析

---

## ⚙ 配置参考

### LLM 模型分配

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `ANALYST_MODEL` | `deepseek-chat` | 纯文本推理与数理逻辑拆解 |
| `MODELER_MODEL` | `deepseek-chat` | 学术术语匹配与模型推荐 |
| `CODER_MODEL` | `deepseek-chat` | 代码生成与异常调试 |
| `WRITER_MODEL` | `deepseek-chat` | 论文写作（支持 Claude / GPT-4o 多模态） |

### RAG 参数

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `RAG_TOP_K` | 5 | 每次检索返回结果数 |
| `RAG_THRESHOLD` | 0.65 | 向量相似度过滤阈值 |
| `BM25_RRF_K` | 60 | RRF 融合常数 |

### 沙箱参数

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `MAX_RETRY` | 3 | Coder 报错重试上限 |
| `EXECUTOR_TIMEOUT` | 60 | 进程执行超时（秒） |

---

## 📊 数据说明

### 赛题 PDF（`data/problems/`）

已包含 **2015–2024 共 45 道 CUMCM 完整赛题**，可直接使用。赛题来源于全国大学生数学建模竞赛官方网站公开发布的材料，整理在此便于检索与练习。

### 持久化 RAG 索引

`rag/chroma_store/` 和 `rag/bm25_index.pkl` 已预先构建，克隆后**开箱即用**，无需重新处理 PDF。

### 论文 PDF（`data/papers/`）

优秀论文 PDF 因**版权原因未包含**在本仓库中。如需重建完整的 RAG 索引（包含论文库），请自行收集论文 PDF 放入 `data/papers/` 目录，然后运行：

```bash
python rag/ingest.py
```

---

## 🛠 技术栈

| 类别 | 技术 |
|------|------|
| Agent 编排 | LangGraph 0.3.21, LangChain 0.3.25 |
| 前端 | Gradio 6.14.0 |
| 向量检索 | ChromaDB 0.5.23, sentence-transformers |
| 关键词检索 | rank-bm25 0.2.2 |
| LLM | DeepSeek, Claude (Anthropic), OpenAI (可选) |
| MCP 通信 | mcp 1.27.0, langchain-mcp-adapters |
| PDF 解析 | PyMuPDF 1.25.5 |
| 数学规划 | PuLP 3.3.1, SciPy 1.15.3, SymPy 1.14.0 |
| 安全沙箱 | subprocess 隔离 + AST 注入拦截 |

---

## 📖 相关文档

- **[docs/白皮书.md](docs/白皮书.md)** — 系统架构设计、RAG 详细设计、各 Agent 实现细节
- **[docs/项目报告.md](docs/项目报告.md)** — 模块目录树、核心函数签名与伪代码

---

## 📄 License & 免责声明

本项目基于 [MIT License](LICENSE) 开源。

- 本项目仅供**学习研究、教学演示**使用。
- 请勿将本系统用于数学建模竞赛作弊，由此产生的一切后果由使用者自行承担。
- `data/problems/` 中的赛题 PDF 版权归全国大学生数学建模竞赛组委会所有。
- 若数据使用存在侵权问题，请联系我们删除。
