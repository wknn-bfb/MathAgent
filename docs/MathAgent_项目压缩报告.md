# MathAgent 项目压缩报告

> 本项目是一个基于多智能体（Analyst、Modeler、Coder、Writer）的数学建模竞赛自动化系统，集成 LLM、RAG、MCP 沙箱执行环境，最终输出建模论文。  
> 本报告仅保留**目录结构**、**核心函数签名与伪代码**、**主要逻辑流程**，省略具体实现细节与测试文件。

---

## 1. 项目目录树

```
MathAgent/
├── config.py                         # 全局配置（路径、API Key、模型名）
├── mcp_server.py                     # MCP 工具服务器（python_executor, plot_generator, web_search）
├── test_mcp.py                       # MCP 工具测试（7个测试用例，略）
├── rag/
│   ├── __init__.py
│   ├── ingest.py                     # PDF 解析、向量化入库、BM25 构建
│   ├── retriever.py                  # 检索接口（向量检索、BM25、RRF、Multi-Query）
│   └── test_retrieval.py             # Phase 1 检索验证（略）
├── agents/
│   ├── __init__.py
│   ├── analyst.py                    # 赛题分析 Agent（拆解小问、RAG、结构化输出）
│   ├── modeler.py                    # 建模推荐 Agent（Hybrid Search + LLM）
│   ├── coder.py                      # 代码生成 Agent（ReAct + MCP 工具）
│   ├── writer.py                     # 论文写作 Agent（摘要、假设、结果分析）
│   ├── test_analyst.py               # Analyst 单元测试（略）
│   ├── test_modeler.py               # Modeler 单元测试（略）
│   ├── test_coder.py                 # Coder 单元测试（略）
│   └── test_writer.py                # Writer 单元测试（略）
├── graph/
│   ├── pipeline.py                   # LangGraph 编排（四个节点顺序执行，降级处理）
│   ├── test_pipeline.py              # Pipeline 单元测试（略）
├── app/
│   ├── app.py                        # Gradio 前端界面（含干预点）
│   └── test_app.py                   # UI 工具函数测试（略）
└── .env.example                      # 环境变量模板
```

> **测试文件说明**：所有 `test_*.py` 用于验收与调试，本报告不再展开。

---

## 2. 核心模块伪代码

### 2.1 `config.py` – 全局配置

无函数，仅定义常量与路径。核心字段：

| 变量                                                         | 作用                       |
| ------------------------------------------------------------ | -------------------------- |
| `ANALYST_MODEL`, `MODELER_MODEL`, `CODER_MODEL`, `WRITER_MODEL` | 各 Agent 使用的 LLM 模型名 |
| `MULTIMODAL_MODELS`                                          | 支持视觉输入的模型集合     |
| `CHROMA_PERSIST_DIR`                                         | ChromaDB 持久化目录        |
| `PROBLEMS_DIR`, `PAPERS_DIR`                                 | 赛题/论文 PDF 存放目录     |
| `RAG_TOP_K`, `RAG_THRESHOLD`, `BM25_RRF_K`                   | 检索参数                   |
| `MAX_RETRY`, `EXECUTOR_TIMEOUT`                              | 代码执行重试与超时         |
| `TMP_DIR`                                                    | 沙箱临时文件目录           |

---

### 2.2 `mcp_server.py` – MCP 工具服务器

向 Coder Agent 暴露三个工具（通过 `FastMCP`）。

#### 工具1：`python_executor(code: str, session_id: str) -> dict`
- **输入**：Python 代码字符串，会话 ID
- **输出**：`{stdout, stderr, success, elapsed_ms, tmp_dir}`
- **伪代码**：
  ```
  1. 根据 session_id 创建安全临时目录（如 ./tmp/session_{id}）
  2. 构造沙箱前缀代码：
     - 禁止写入 TMP_DIR 以外的路径（重写 open）
     - 禁止网络访问（socket 替换为阻塞类）
  3. 将用户 code 拼接前缀，写入临时 .py 文件
  4. 子进程执行，捕获 stdout/stderr，设置超时
  5. 删除临时脚本，返回结果
  ```

#### 工具2：`plot_generator(code: str, session_id: str) -> dict`
- **输入**：matplotlib 代码（不含 `plt.show()`）
- **输出**：`{image_base64, plot_description, format, success, stderr}`
- **伪代码**：
  ```
  1. 创建临时目录
  2. 注入图片捕获代码：
     - 设置 matplotlib.use('Agg')
     - 执行用户代码
     - 将当前 figure 保存到 BytesIO，转 base64
     - 打印标记 PLOT_BASE64_START ... END
  3. 子进程执行，从 stdout 提取 base64
  4. 调用 LLM（DeepSeek）生成图表描述（_generate_plot_description）
  5. 返回 base64 与描述
  ```

#### 工具3：`web_search(query: str, max_results: int = 3) -> dict`
- **输入**：查询词，最大结果数（≤3）
- **输出**：`{results: [{title, url, snippet}], success, error}`
- **伪代码**：调用 Tavily API，返回搜索结果。

---

### 2.3 `rag/ingest.py` – 数据入库

#### 函数：`parse_filename(filename: str) -> dict`
- **输入**：PDF 文件名（如 `2021A.pdf` 或 `2021A_paper1.pdf`）
- **输出**：`{year, question, type, index, source}`
- **伪代码**：正则匹配年份+题号，判断 `type` 是否包含 `paper/论文/序号`。

#### 函数：`extract_chunks(pdf_path: str, meta: dict) -> list[dict]`
- **输入**：PDF 路径，元数据
- **输出**：chunk 列表，每个含 `text` 和 `metadata`
- **伪代码**：
  ```
  1. 用 PyMuPDF 提取全文
  2. 按连续空行切段落
  3. 识别短标题（<40 字且无标点结尾），作为下一段的上下文前缀
  4. 过短段落 (<50 字符) 丢弃
  5. 超长段落 (>512 字符) 按句子二次切分
  6. 构造 chunk：内容 = "[标题] 段落文本"；metadata 来自 meta
  7. 返回 chunks
  ```

#### 函数：`ingest_directory(pdf_dir, collection_name, client, embed_fn, reset) -> list[dict]`
- **输入**：目录路径，Chroma collection 名称等
- **输出**：所有 chunks 列表
- **伪代码**：
  ```
  1. 若 reset 则删除已有 collection
  2. 获取或创建 Chroma collection（使用 SentenceTransformer 嵌入）
  3. 遍历目录下所有 PDF：
       a. 调用 parse_filename → 若失败则记录跳过
       b. 调用 extract_chunks → 若失败则记录
       c. 为每个 chunk 生成唯一 ID（source_index_seq）
       d. 与 collection 现有 ID 去重
       e. 新增的 batch add 到 Chroma
  4. 打印跳过统计，返回所有 chunks
  ```

#### 函数：`build_bm25_index(problems_chunks, papers_chunks) -> None`
- **输入**：赛题/论文的 chunks 列表
- **输出**：保存 BM25 索引 pickle 文件
- **伪代码**：
  ```
  1. 分词函数：空格切分 + 2-gram 中文
  2. 对 problems 和 papers 分别构建 BM25Okapi 对象
  3. 保存结构 {"problems": {"index":..., "corpus":..., "metas":...}, "papers": ...}
  4. 序列化到 config.BM25_INDEX_PATH
  ```

---

### 2.4 `rag/retriever.py` – 检索接口

#### 函数：`get_collection(collection_name) -> chromadb.Collection`
- **输入**：collection 名称（`cumcm_problems` / `cumcm_papers`）
- **输出**：Chroma collection 对象（懒加载，带缓存）

#### 函数：`_vector_search(query, collection_name, top_k) -> list[dict]`
- **输入**：查询字符串
- **输出**：hits 列表，每项 `{text, metadata, score}`（相似度 ≥ 阈值）
- **伪代码**：调用 `collection.query`，将 distance 转为 similarity，过滤阈值。

#### 函数：`_bm25_search(query, collection_name, top_k) -> list[dict]`
- **输入**：查询字符串
- **输出**：hits 列表，每项 `{text, metadata, score}`
- **伪代码**：
  ```
  1. 加载 BM25 索引（懒加载）
  2. 分词查询，调用 index.get_scores
  3. 取 top_k 个 score>0 的结果，构造 hits
  ```

#### 函数：`rrf_merge(vec_hits, bm25_hits, k, top_n) -> list[dict]`
- **输入**：两个 hits 列表，RRF 常数 k，输出数量 top_n
- **输出**：融合后 hits，每项带 `rrf_score`
- **伪代码**：
  ```
  1. 对 vec_hits 每个 hit：key = source+前30字，rank 位置，score += 1/(k+rank+1)
  2. 同样处理 bm25_hits
  3. 按总分降序，取前 top_n，添加 rrf_score 字段
  ```

#### 函数：`multi_query_retrieve(objectives: list[str], collection_name) -> list[dict]`
- **输入**：多个小问目标字符串
- **输出**：合并去重后的 hits（按向量相似度排序）
- **伪代码**：对每个 objective 调用 `_vector_search`，全局去重后按 score 降序。

#### 函数：`hybrid_retrieve(query: str, collection_name) -> list[dict]`
- **输入**：单个查询字符串
- **输出**：RRF 融合后的 hits（向量+BM25）
- **伪代码**：分别调用 `_vector_search` 和 `_bm25_search`，然后 `rrf_merge`。

---

### 2.5 `agents/analyst.py` – 赛题分析 Agent

#### 函数：`run_analyst(problem_text: str, verbose: bool) -> dict`
- **输入**：赛题原文
- **输出**：
  ```json
  {
    "agent": "Analyst",
    "stage": "problem_analysis",
    "output": {
      "background": "string",
      "constraints": ["..."],
      "objectives": ["..."],
      "key_variables": ["..."],
      "retrieved_cases": ["2021-A", ...],
      "case_insights": "string",
      "sub_questions": ["..."]   // 拆解出的小问
    },
    "tokens_used": int,
    "elapsed_ms": int
  }
  ```
- **伪代码**：
  ```
  1. Step 1：小问拆解（轻量 LLM）
     - 用 prompt 要求输出 JSON {"objectives": [...]}
     - 解析出 objectives_for_rag
  2. Step 2：Multi-Query RAG 检索赛题库
     - 调用 multi_query_retrieve(objectives_for_rag, COLLECTION_PROBLEMS)
     - 提取 retrieved_cases 来源列表
  3. Step 3：主分析 LLM
     - 构造 prompt（背景、约束、目标、RAG 上下文）
     - 要求输出结构化 JSON（background, constraints, objectives, key_variables, retrieved_cases, case_insights）
     - 解析 JSON，清洗格式
  4. 校验：用真实的 rag_sources 覆盖 LLM 可能幻构的 retrieved_cases
  5. 返回结果，记录耗时
  ```

---

### 2.6 `agents/modeler.py` – 建模推荐 Agent

#### 函数：`run_modeler(analyst_result: dict, verbose: bool) -> dict`
- **输入**：Analyst 的输出（含 objectives、background、constraints 等）
- **输出**：
  ```json
  {
    "agent": "Modeler",
    "stage": "model_selection",
    "output": {
      "recommended_models": [
        {
          "name": "模型名",
          "applicable_to": "适用于哪个小问",
          "reason": "理由",
          "limitation": "局限性",
          "reference_source": "RAG 来源"
        }
      ],
      "assumptions": ["假设1", ...],
      "solution_framework": "整体求解思路",
      "rag_sources": ["来源1", ...]
    },
    "tokens_used": int,
    "elapsed_ms": int
  }
  ```
- **伪代码**：
  ```
  1. 构建检索查询：
     - 使用 objectives、key_variables、background 前50字
  2. Hybrid Search 检索论文库：
     - 对每个查询调用 hybrid_retrieve，合并去重
  3. 构建 RAG 上下文（取 top 6 篇论文的片段）
  4. LLM 建模推荐：
     - prompt 包含 analyst 结果 + RAG 上下文
     - 要求输出 recommended_models、assumptions、solution_framework
  5. 校验：reference_source 必须来自真实 rag_sources，否则标记“未命中”
  6. 返回结果
  ```

---

### 2.7 `agents/coder.py` – 代码生成 Agent（ReAct）

#### 函数：`run_coder(analyst_result: dict, modeler_result: dict, verbose: bool) -> dict`
- **输入**：Analyst 和 Modeler 的输出
- **输出**：
  ```json
  {
    "agent": "Coder",
    "stage": "code_execution",
    "output": {
      "numerical_results": {
        "q1": {"objective": "...", "result": {...}, "stdout": "..."},
        ...
      },
      "numerical_analysis": "数值逻辑分析文本",
      "plot_description": "图表描述",
      "image_base64": "base64 string",
      "code_summary": "统计信息",
      "tmp_files": ["路径..."],
      "needs_review": bool
    },
    "session_id": "xxx",
    "elapsed_ms": int
  }
  ```
- **伪代码**：
  ```
  1. 生成 session_id，创建临时目录
  2. 构建 context（背景、约束、假设、推荐模型、框架）
  3. 创建 ReAct Agent（工具：python_executor, plot_generator, web_search）
  4. 对每个小问（objectives 列表）：
        a. 获取该小问对应的推荐模型（按索引匹配）
        b. 生成 task_prompt，要求编写代码、执行、调试、绘图
        c. 调用 agent.invoke，限制递归深度
        d. 从消息历史中提取 stdout、stderr、数值结果（JSON）
        e. 记录该步骤结果
  5. 汇总所有小问的数值结果到 numerical_results
  6. 从消息历史中找出最后一次成功的 plot_generator 调用，重新执行获得真实 base64（因为工具返回时已截断）
  7. 调用 LLM 生成 numerical_analysis（数值逻辑关联）
  8. 若某小问失败则标记 needs_review = True
  9. 清理临时文件（由调用者执行 cleanup_coder_session）
  ```

---

### 2.8 `agents/writer.py` – 论文写作 Agent

#### 函数：`build_writer_context(analyst_result, modeler_result, coder_result) -> dict`
- **输入**：三个 Agent 结果
- **输出**：压缩后的 writer_context，包含 `background`, `objectives`, `constraints`, `models`, `assumptions`, `num_results`, `numerical_analysis`, `plot_description`, `image_base64`, `needs_review`, `abstract_anchors`（含 `model_names`, `key_numbers`, `constraints_met`）

#### 函数：`run_writer(writer_context: dict, verbose: bool) -> dict`
- **输入**：writer_context
- **输出**：
  ```json
  {
    "agent": "Writer",
    "stage": "paper_generation",
    "output": {
      "abstract": "摘要文本",
      "assumptions_section": "规范化的假设章节",
      "result_analysis": "结果分析章节",
      "mode": "multimodal" | "text"
    },
    "tokens_used": int,
    "elapsed_ms": int
  }
  ```
- **伪代码**：
  ```
  1. 判断是否多模态模式：
     如果 WRITER_MODEL 在多模态集合中 且 writer_context 有 image_base64 → multimodal，否则 text
  2. 根据模式初始化 LLM（Claude / OpenAI / DeepSeek）
  3. 生成摘要：
     - 使用 ABSTRACT_SYSTEM，强制要求包含 abstract_anchors 中的模型名和关键数值
     - 多模态模式：将图片作为 HumanMessage 的一部分发送
     - 文本模式：使用 plot_description 代替图片
  4. 生成假设章节：
     - 将原始 assumptions 列表润色为带序号、语言严谨的段落
  5. 生成结果分析：
     - 要求引用具体数值、分析逻辑关联、解读图表（如有）
  6. 返回三个片段
  ```

---

### 2.9 `graph/pipeline.py` – LangGraph 编排

#### 状态定义 `GraphState` (TypedDict)
- `problem_text`, `analyst_result`, `modeler_result`, `coder_result`, `writer_result`, `human_feedback`, `current_stage`, `error_log`, `needs_review`

#### 节点函数（每个执行对应 Agent，并捕获异常）

- `analyst_node(state)` → 调用 `run_analyst`，更新 `analyst_result` 和 `current_stage`
- `modeler_node(state)` → 调用 `run_modeler`
- `coder_node(state)` → 调用 `run_coder`
- `writer_node(state)` → 先调用 `build_writer_context`，再调用 `run_writer`

所有节点都包装 `_safe_run`，捕获异常后写入 `error_log`，设置 `needs_review = True`，但**流程继续**。

#### 路由函数（Phase 5 预留干预点）
- `_route_after_analyst`, `_route_after_modeler`, `_route_after_coder` 目前直接返回下一节点名。

#### 主要入口
- `run_pipeline(problem_text, human_feedback)` → 编译图，调用 `graph.invoke`，返回最终 State。
- `run_pipeline_stream(problem_text, human_feedback, initial_state)` → 按顺序逐个节点执行并 yield，支持断点续跑（通过 `initial_state` 中的 `current_stage` 决定跳过已完成的节点）。

---

### 2.10 `app/app.py` – Gradio 前端

#### 主要函数（UI 回调）

- `run_and_update(problem_text, current_state, initial_state)` → 流式调用 `run_pipeline_stream`，逐步更新 UI 中的表格、代码、图片、论文片段等。
- `rerun_from_analyst(override_obj, override_con, state)` → 人工修改 Analyst 结果后，从 modeler 节点重跑。
- `rerun_from_modeler(override_models, state)` → 修改模型列表后，从 coder 节点重跑。
- `rerun_from_coder(override_rerun, state)` → 指定重算某些小问，从 coder 节点重跑。
- 辅助函数：`_progress_html`（生成顶部进度条），`_models_to_df`, `_build_code_markdown`, `_b64_to_pil_html`, `_export_markdown` 等。

#### UI 布局（Gradio Blocks）
- 左侧控制栏：输入赛题文本，执行按钮。
- 右侧多标签页：问题分析、建模方案、求解代码、论文写作、运行日志。
- 每个标签页下方有折叠的“干预面板”，允许用户覆盖上一阶段结果并重跑后续流程。

---

## 3. 测试文件概要（一笔带过）

| 文件                | 测试内容                                                     |
| ------------------- | ------------------------------------------------------------ |
| `test_mcp.py`       | MCP 三个工具的正常/错误/超时/沙箱拦截/绘图/搜索测试。        |
| `test_retrieval.py` | RAG 检索的 Multi-Query 覆盖、术语匹配、Hybrid vs 向量对比、多样性验证。 |
| `test_analyst.py`   | Analyst 输出结构、RAG 命中、降级、不同赛题适应性。           |
| `test_modeler.py`   | Modeler 输出结构、RAG 来源合法性、模型与目标对应性、Analyst→Modeler 链路。 |
| `test_coder.py`     | 简单数值计算、图表生成、numerical_analysis 生成、全链路 Analyst→Modeler→Coder 测试及临时文件清理。 |
| `test_writer.py`    | 摘要质量、假设润色、结果分析、多模态/文本模式切换、build_writer_context 正确性。 |
| `test_pipeline.py`  | Pipeline 正常路径、降级路径（各 Agent 依次失败）、GraphState 完整性。 |
| `test_app.py`       | UI 辅助函数单元测试（进度条、安全取值、DataFrame 转换、Markdown 导出等）。 |

---

**报告结束** – 以上为 MathAgent 项目的完整结构及核心逻辑压缩版本，适合用于课程汇报或快速理解系统设计。