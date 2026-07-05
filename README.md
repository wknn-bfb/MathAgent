# MathAgent · CUMCM 智能建模助手

> 面向全国大学生数学建模竞赛（CUMCM）的多智能体协同辅助系统，集成 LLM、混合检索增强生成（Hybrid RAG）及 MCP 沙箱执行环境，实现从**赛题解析 → 模型推荐 → 代码求解 → 论文写作**的全自动化管线。

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.3.21-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Gradio](https://img.shields.io/badge/Gradio-6.14.0-red.svg)](https://github.com/gradio-app/gradio)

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
         ┌─────────────────────────┐
         │    Gradio Web UI        │
         │  流式日志 · 标签页分离   │
         │  非阻塞人工干预面板      │
         └─────────────────────────┘
```

---

## ✨ 核心特性

- **🤖 四阶段多智能体协同** — Analyst（赛题理解）→ Modeler（模型推荐）→ Coder（代码执行）→ Writer（论文生成），每个 Agent 由独立的 LLM 驱动，职责分明
- **🔍 混合 RAG 检索** — 向量相似度 + BM25 关键词匹配 + RRF 融合重排，赛题库与论文库两套独立索引，解决纯向量检索易被背景描述干扰的问题
- **🛡 MCP 安全沙箱** — Coder Agent 通过 MCP 协议调用 `python_executor`，对文件 I/O 与网络访问进行动态拦截，子进程超时熔断，确保代码执行安全
- **📈 多模态论文写作** — 自动生成图表后直接传入视觉 LLM，实现图文互动的深度分析；纯文本模式下自动降级为文字描述
- **🔧 人工干预 & 断点续跑** — 每个阶段结果可人工修改，支持从任意节点重跑后续流程，不浪费前置 Token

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
├── app/
│   └── app.py                 # Gradio Web 前端
│
├── tests/                     # 单元测试（8 个文件）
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
- pip

### 2. 安装依赖

```bash
git clone https://github.com/<your-username>/MathAgent.git
cd MathAgent
pip install -r requirements.txt
```

### 3. 配置 API Key

```bash
cp .env.example .env
```

编辑 `.env`，填入你的 API Key：

```env
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx     # 必填
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxxxxxx # 必填（Writer 默认用 Claude）
TAVILY_API_KEY=tvly-xxxxxxxxxxxxxxxx      # 必填（web_search 工具）
```

> LLM 模型可在 `.env` 中覆盖，详见 [配置参考](#-配置参考)。

### 4. 启动

```bash
python app/app.py
```

浏览器打开 Gradio 提供的本地链接（默认 `http://127.0.0.1:7860`）。

### 5. 使用

1. 在左侧输入框粘贴数学建模赛题文本（也可以从 `data/problems/` 中找到历年真题）
2. 点击 **「开始建模」**
3. 观察右侧 5 个 Tab 页逐步展示：问题分析 → 建模方案 → 求解代码 → 论文写作 → 运行日志
4. 如需修改某个阶段的结果，在对应 Tab 下的干预面板中编辑并点击重跑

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
