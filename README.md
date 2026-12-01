<div align="center">

# 📐 MathAgent Studio

### 面向 **MCM/ICM 美赛** 与 **CUMCM 国赛** 的开源多智能体数学建模工作台

> **题目拆解 → 混合 RAG 建模 → 安全沙箱求解与秒级调参 → 双栏 KaTeX 写作与 `booktabs` 三线表一键交付**

<p>
  <a href="https://wknn-bfb.github.io/MathAgent/"><strong>🌐 在线零配置 Demo 预览</strong></a>
  ·
  <a href="README_EN.md"><strong>📖 English (MCM/ICM Edition)</strong></a>
  ·
  <a href="#-快速开始"><strong>🐳 Docker 一键启动</strong></a>
  ·
  <a href="#-2026-byok-模型搭配指南"><strong>🤖 模型配置推荐</strong></a>
</p>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-15-111827?style=flat-square&logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.3.21-FF6B00?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![Docker](https://img.shields.io/badge/Docker-Compose_Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](#-方式一docker-一键启动完整版推荐参赛队伍)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)

</div>

---

## 💡 为什么参赛队伍需要 MathAgent Studio？

传统大模型套壳往往只是“一次性盲盒生成长文本”——漏掉约束、编造数据、代码报错、或者最后一晚折腾 LaTeX 三线表崩溃。**MathAgent Studio** 从实际参赛工作流出发，将全链路拆成**可暂停、可改表、可就地改代码、可溯源导出**的四个协作阶段：

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>🎯 双赛场原生支持（CUMCM + MCM/ICM）</h4>
      <ul>
        <li>一键切换 <b>国赛 CUMCM 中文（<code>ctexart</code>）</b> 与 <b>美赛 MCM/ICM 英文（<code>article</code>）</b></li>
        <li>自动将符号表/结果表转为标准 <b>LaTeX <code>booktabs</code> 三线表</b> 与 <code>\label/\ref</code> 图表引用</li>
        <li>一键打包下载 <code>paper.md</code> + <code>paper.tex</code> + <code>paper.docx</code> + <code>figures/*.png</code></li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h4>🛡️ 真沙箱求解 &amp; 约束自动验算</h4>
      <ul>
        <li>基于 MCP 子进程隔离沙箱执行 SciPy / PuLP / Matplotlib</li>
        <li>支持在代码框<b>直接修改几行代码后免 LLM 秒级重跑</b>，实时刷新输出与图表</li>
        <li>自动解析 <code>[校验]</code> / <code>[Constraint]</code> 验算输出，约束违背即时标红拦截</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>🔑 BYOK 隐私安全 &amp; 任意模型混搭</h4>
      <ul>
        <li>前端右上角直接配置各家 <code>Base URL / API Key / Model</code>，按 Agent 分工混搭</li>
        <li>密钥仅保存在本地浏览器 <code>localStorage</code>，<b>服务端 SQLite 永不落盘明文 Key</b></li>
        <li>支持 <b>Auto 全自动</b>、<b>逐步审阅暂停</b> 与 <b>秒级安全中止</b></li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h4>📚 开箱即用 45 道真题混合 RAG</h4>
      <ul>
        <li>仓库预置 <b>2015–2024 年 45 道 CUMCM 真题 PDF</b> 与 ChromaDB + BM25 混合索引</li>
        <li>集成 <code>jieba</code> 数学建模领域词典分词 + RRF 融合排序 + 本地缓存离线加载</li>
        <li>可选接入 <b>Tavily</b> 为建模方案实时检索最新前沿方法</li>
      </ul>
    </td>
  </tr>
</table>

---

## 🚀 快速开始

### 🐳 方式一：Docker 一键启动完整版（推荐参赛队伍）

无需本地折腾 Python、PyTorch 或 Node.js 环境，所有模型密钥、上传数据与导出论文全部留在自己电脑或校内服务器：

```bash
git clone https://github.com/wknn-bfb/MathAgent.git
cd MathAgent
docker compose up --build
```

启动后访问：**`http://127.0.0.1:3000`**（API 文档：`http://127.0.0.1:8000/docs`）。

### 🌐 方式二：零配置在线只读 Demo

只想先看效果、不填任何 API Key？直接打开 GitHub Pages 演示站，完整体验已预置的 **国赛 2023A 定日镜场优化** 与 **美赛 MCM 冷链选址与灵敏度分析** 全阶段产物、源码与 KaTeX 双栏排版：

👉 **[https://wknn-bfb.github.io/MathAgent/](https://wknn-bfb.github.io/MathAgent/)**

<details>
<summary>📦 想自己托管静态 Demo 或用本地 Python/Node 源码启动？点此展开</summary>

1. **GitHub Pages / Vercel 静态托管**
   - **GitHub Pages**：在仓库 `Settings → Pages → Source` 选择 **GitHub Actions**，自带工作流 [`.github/workflows/pages-demo.yml`](.github/workflows/pages-demo.yml) 会自动构建静态站点；
   - **Vercel**：Root Directory 填 `frontend`，环境变量设 `NEXT_PUBLIC_STATIC_DEMO=true`，Output Directory 填 `out`。
   - *安全说明：静态网页仅做零后端安全展示，运行个人赛题与 Python 沙箱请使用本地 Docker 或源码启动。*

2. **本地源码运行（Python 3.10+ & Node.js 18+）**
   ```bash
   pip install -r requirements.txt
   cd frontend && npm install && cd ..
   python start.py
   ```
   Windows PowerShell 也可直接运行 `./scripts/dev.ps1`；可选参考 [`.env.example`](.env.example) 设置后端兜底环境变量。

</details>

---

## 🤖 2026 BYOK 模型搭配指南

点击页面右上角 **「配置 API Key」**，既可全局使用单个模型，也可开启 **「分 Agent 独立覆盖」** 组合出最优性价比（`Writer` 若使用多模态模型将自动直读高清图表撰写分析）：

### 推荐组合套餐

| 场景定位 | `Analyst`（拆解） &amp; `Modeler`（选型） | `Coder`（编程求解） | `Writer`（多模态论文撰写） |
| :--- | :--- | :--- | :--- |
| **💰 极致性价比（主力推荐）** | `deepseek-flash` | `deepseek-v4-pro` | `deepseek-flash` 或 `qwen3.8-omni-flash` |
| **🏆 复杂机理/美赛英文冲奖** | `gpt-6.2-sol` / `deepseek-v4-pro` | `claude-sonnet-5-5` / `gpt-6.2-astra` | `claude-opus-5-5` / `gpt-6.1-terra` |
| **🏠 全离线私有化部署** | Ollama `qwen3.8:27b` | Ollama `qwen3.8:27b` | Ollama `qwen3.8:27b`（纯文本） |

### 主流兼容平台参考 Model ID

> 模型迭代较快，下表整理自各平台最新官方 API 文档，实际使用时以各平台控制台为准，也可随时在前端下拉框手动输入任意模型名并点击 **「测试默认连接」** 验证。

| 服务商 | Base URL | 推荐 Model ID | 视觉看图 |
| :--- | :--- | :--- | :---: |
| **DeepSeek** | `https://api.deepseek.com/v1` | `deepseek-flash`（V4.1 Flash）、`deepseek-v4-pro` | `flash` 支持 |
| **OpenAI** | `https://api.openai.com/v1` | `gpt-6.2-sol`、`gpt-6.2-astra`、`gpt-6.1-terra`、`gpt-6-luna` | ✅ |
| **Anthropic Claude** | `https://api.anthropic.com` | `claude-sonnet-5-5`、`claude-opus-5-5`、`claude-fable-5-2`、`claude-haiku-5-5` | ✅ |
| **阿里百炼 (Qwen)** | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen4-max`、`qwen3.7-plus`、`qwen3.8-flash`、`qwen3.8-omni-flash` | `qwen4` / `omni` |
| **智谱 GLM** | `https://open.bigmodel.cn/api/paas/v4` | `glm-5.3`、`glm-5.3-Flash`、`glm-5`、`glm-4.7-flash` | `GLM-5` / `v` |
| **Google Gemini** | OpenAI 兼容网关 / 中转 | `gemini-3.8-flash`、`gemini-3-pro`、`gemini-3.1-pro-preview` | ✅ |
| **本地 Ollama** | `http://127.0.0.1:11434/v1` | `qwen3.8:27b`、`qwen2.5:14b`、`llama3.1:8b` | 视权重而定 |

---

## 🏗 系统架构

```text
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

## 📊 预置历年真题库 &amp; 项目结构

仓库内置 **2015–2024 共 45 道 CUMCM 完整真题**（`data/problems/`）与预构建混合检索索引（`rag/chroma_store/` + `rag/bm25_index.pkl`）。

<details>
<summary>📁 查看完整目录结构与测试命令</summary>

```text
MathAgent/
├── config.py                  # 全局配置（路径、默认模型、多模态前缀匹配）
├── mcp_server.py              # MCP 安全沙箱工具（python_executor / plot_generator / web_search）
├── start.py                   # 前后端一键启动脚本（FastAPI + Next.js）
├── docker-compose.yml         # Docker 全栈编排
├── Dockerfile.backend / Dockerfile.frontend
│
├── agents/                    # 四阶段智能体（Analyst / Modeler / Coder / Writer）
├── graph/pipeline.py          # LangGraph 状态机（断点续跑、逐步暂停、秒级安全中止）
├── rag/                       # Jieba 领域分词 + ChromaDB + BM25 + RRF 混合检索
├── api/                       # FastAPI REST + SSE、SQLite 持久化、Demo 快照与样例
├── utils/                     # BYOK 工厂、PDF/表格 EDA、booktabs 学术交付导出器
├── frontend/                  # Next.js 15 + TypeScript + Tailwind v4 + KaTeX 工作台
├── data/problems/             # 2015–2024 年 45 道 CUMCM 真题 PDF
└── tests/                     # 53 项自动化单元测试与端到端回归测试
```

运行自动化测试：

```bash
python -m unittest discover -s tests -p "test_*.py"
```

</details>

---

## 📄 开源协议

基于 [MIT License](LICENSE) 开源。如果 **MathAgent Studio** 帮你的队伍节省了国赛或美赛的宝贵时间，欢迎点一颗 **⭐ Star** 支持我们！
