# MathAgent · CUMCM 智能建模助手

## 项目终期交付与技术总结白皮书 (v3.0 最终发布版)

> **项目定位**：面向全国大学生数学建模竞赛（CUMCM）的多智能体协同辅助系统。集成大语言模型（LLM）、混合检索增强生成（Hybrid RAG）及基于 MCP 协议的沙箱执行环境，实现从赛题解析到核心论文片段生成的自动化管线。

## 一、 系统架构与数据流向

### 1.1 整体拓扑架构

```
用户输入赛题（文本 / 富文本）
          │
          ▼
┌─────────────────────────────────────────────────────┐
│             LangGraph Pipeline 状态机                │
│    (基于 LangGraph 0.3.21 编排 / 支持断点续跑)      │
└──────┬──────────────┬──────────────┬────────────────┘
       │              │              │
       ▼              ▼              ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────────────┐
│ Analyst      │ │ Modeler      │ │ Coder                │
│ Agent        │ │ Agent        │ │ Agent (ReAct)        │
│              │ │              │ │                      │
│ 题目理解      │ │ 模型选择      │ │ 代码执行 · 图表生成   │
│ 问题拆解      │ │ 方法推荐      │ │ numerical_analysis  │
│              │ │              │ │ 安全沙箱网络隔离     │
│ ▼ Multi-Query│ │ ▼ Hybrid     │ │ ▼ MCP Tools         │
│ RAG 赛题库   │ │ Search 论文库 │ │ python_executor     │
│ Top-5 去重   │ │ Top-5 RRF融合 │ │ plot_generator      │
└──────┬───────┘ └──────┬───────┘ └──────────┬───────────┘
       │                │                    │
       └────────────────┼────────────────────┘
                        │
                        ▼ [通过 build_writer_context() 压缩状态]
         ┌──────────────────────────────────────────┐
         │               Writer Agent               │
         │  ├─ 多模态模式：Image + numerical_analysis │
         │  └─ 降级模式：Plot_desc + 数值推理         │
         │  ⚠️ 摘要强绑定 abstract_anchors 锚点       │
         └──────────────────┬───────────────────────┘
                            │
                            ▼
         ┌──────────────────────────────────────────┐
         │               Gradio 6.14.0 UI           │
         │  流式日志 · Tab页分离 · 非阻塞式人工干预面板│
         └──────────────────────────────────────────┘
```

### 1.2 全局配置规范 (`config.py`)

系统采用绝对路径锚定与分流路由设计，核心参数及阈值控制如下：

Python

```
import os
from pathlib import Path

# ── 路径绝对化 ──
ROOT = Path(__file__).parent.resolve()

# ── LLM 路由分配 ──
ANALYST_MODEL = "deepseek-chat"      # 纯文本推理与数理逻辑拆解
MODELER_MODEL = "deepseek-chat"      # 精准学术术语匹配与推荐
CODER_MODEL = "deepseek-chat"        # 代码生成、异常调试与代码纠错
WRITER_MODEL = "claude-sonnet-4-20250514"  # 视觉图表阅读与高学术水准写作
MULTIMODAL_MODELS = {"claude-sonnet-4-20250514", "gpt-4o"}

# ── RAG 检索参数 ──
CHROMA_PERSIST_DIR = str(ROOT / "rag/chroma_store")
BM25_INDEX_PATH = str(ROOT / "rag/bm25_index.pkl")
RAG_TOP_K = 5
RAG_THRESHOLD = 0.65
BM25_RRF_K = 60                      # RRF 融合常数

# ── 沙箱运行参数 ──
MAX_RETRY = 3                        # Coder 报错重试上限
EXECUTOR_TIMEOUT = 60                # 进程级执行熔断超时（秒）
TMP_DIR = str(ROOT / "tmp")          # 绝对化受控临时目录
MCP_SERVER_PATH = str(ROOT / "mcp_server.py")
```

## 二、 RAG (检索增强生成) 详细设计

系统内嵌两套独立隔离的 RAG 语料 Collection：**赛题库 (`cumcm_problems`)** 与 **论文库 (`cumcm_papers`)**。

### 2.1 文本清洗与无损分块 (`rag/ingest.py`)

1. **解析与正则路由**：通过 PyMuPDF 提取原始 PDF 文本。通过 `parse_filename` 函数提取元数据，采用正则 `\d{4}-[A-Z]` 捕获年份与题号，自动兼容常规赛题（如 `2021A.pdf`）及特殊赛题（如 `2021E_paper1.pdf`）。
2. **语义块切分 (`extract_chunks`)**：
   - 以连续空行为硬性边界划分原始段落。
   - **上下文衔接**：遍历文本时，若某行长度 $<40$ 字符且没有标点符号结尾，将其识别为“章节短标题”，作为属性暂存，并自动将其作为前缀（形如 `"[标题] 段落文本"`) 注入到紧随其后的段落块中，保证数学推导和公式块的完整语境。
   - 过滤长度 $<50$ 字符的噪声块。
   - 若段落长度 $>512$ 字符，则按句号或分号进行二次语义切分。
3. **持久化层**：利用 `sentence-transformers` 的 `paraphrase-multilingual-MiniLM-L12-v2` 嵌入模型生成 384 维向量，写入 ChromaDB。同时，对语料进行空格切分及中文 2-gram 分词，通过 `pickle` 序列化持久化为内存级 `BM25Okapi` 索引文件。

### 2.2 检索接口实现 (`rag/retriever.py`)

- **Analyst Agent — 多查询检索 (`multi_query_retrieve`)**：

  接受由轻量级 LLM 预先拆解出的子问目标列表（`objectives: list[str]`）。对列表中每个独立的目标字符串分别调用 ChromaDB 的向量检索，对多路返回的 `Top-K` 结果进行全局唯一性去重（依据 `source` + 文本前50字生成 key），按相似度得分重排后统一输出，防止漏检。

- **Modeler Agent — 混合检索 (`hybrid_retrieve`)**：

  采用向量相似度与 BM25 分数并行检索。向量检索结果（过滤低于 `0.65` 的相似度）与 BM25 结果统一输入 RRF 融合函数。通过计算公式：

  $$score_{RRF}(d) = \frac{1}{60 + rank_{vec}(d)} + \frac{1}{60 + rank_{bm25}(d)}$$

  输出最终融合重排后的 Top-5 语义片段，解决了纯向量检索易被背景描述干扰的问题。

## 三、 多 Agent 协同与节点详细设计

### 3.1 Analyst Agent (`agents/analyst.py`)

- **输入**：赛题原文（`problem_text`）。

- **精细流转链条**：

  1. **轻量拆解**：调用 `deepseek-chat` 执行轻量化 Prompt，将赛题纯文本剥离为极简的子问目标 JSON 数组 `{"objectives": ["...", "..."]}`。
  2. **RAG 触发**：将该数组传入 `multi_query_retrieve`，检索 `cumcm_problems` 赛题库。
  3. **主推理**：组装赛题原文和检索到的历史赛题片段，调用主 LLM，强行约束其输出标准化 JSON 结构。

- **Prompt 约束规范**：

  - *注：所有 Prompt 中的 JSON 示例花括号在代码层均已双写转义（如 `{{ "background": "..." }}`）以通过 LangChain 校验。*

  - **核心输出结构**：

    JSON

    ```
    {
      "background": "赛题背景与所涉及的核心工程/经济领域描述",
      "constraints": ["约束条件1（含定量边界）", "约束条件2"],
      "objectives": ["小问1的绝对求解目标", "小问2的绝对求解目标"],
      "key_variables": ["关键决策变量1", "状态变量2"],
      "retrieved_cases": ["2021-A", "2019-B"],
      "case_insights": "历史赛题对本题的启发与借鉴意义",
      "sub_questions": ["拆解出的标准子问描述"]
    }
    ```

  - **硬清洗校验**：LLM 推理结束后，系统在 Python 代码层直接提取 RAG 检索的物理元数据（`meta["source"]`），并强行覆盖 `retrieved_cases` 字段，从物理层斩断 LLM 对参考文献的幻觉。

### 3.2 Modeler Agent (`agents/modeler.py`)

- **输入**：Analyst Agent 的 JSON 输出字典。

- **精细流转链条**：

  1. 提取 Analyst 的 `objectives` 和 `key_variables` 拼接成检索关键词，触发 `hybrid_retrieve` 检索 `cumcm_papers` 优秀论文库。
  2. 抽取 Top-5（通常包含约 6 篇论文的语义片段）构建 RAG 增强上下文。
  3. 调用大模型，将检索片段与模型库对齐，产出算法推荐方案。

- **核心输出结构**：

  JSON

  ```
  {
    "recommended_models": [
      {
        "name": "具体数学模型或算法名称（如：混合整数线性规划）",
        "applicable_to": "对应的小问标识（如：小问1）",
        "reason": "详尽的适用理由与数理依据",
        "limitation": "该模型在本题场景下的潜在局限性",
        "reference_source": "引用的历史一等奖论文编号或年份"
      }
    ],
    "assumptions": ["针对赛题边界做出的合理数学假设1", "假设2"],
    "solution_framework": "多模型耦合的整体求解算法步骤总体框架",
    "rag_sources": ["真实命中的源文件1", "源文件2"]
  }
  ```

- **来源合法性断言**：代码层内置断言校验，若 `recommended_models` 中的 `reference_source` 未包含在 `rag_sources` 集合中，系统会自动将该字段强制清洗为 `"未命中库（通用数学方法建议）"`。

### 3.3 Coder Agent (`agents/coder.py`)

系统唯一的 ReAct 智能体，使用 `create_react_agent` 构建，并直接通过 `langchain-mcp-adapters` 与 MCP 工具服务器通信。

```
[Coder ReAct 闭环]
   Thought  ──► 决策当前小问的数学实现逻辑
   Action   ──► 调用指定 MCP 工具 (Stdio 通信模式)
   Observation ◄─ 返回执行状态 / 捕获捕获 Stdout 及 Stderr
   (最大循环重试: 3次)
```

- **独占 MCP 工具集实现规范 (`mcp_server.py`)**：
  1. `python_executor(code: str, session_id: str)`：
     - **安全沙箱**：依据 `session_id` 创建物理隔离的绝对路径目录 `./tmp/session_{id}/`。
     - **动态注入拦截**：在执行代码前，自动拼接前缀代码，通过重写内建 `open` 函数拦截对受控临时目录以外的写操作，同时替换 `socket` 模块阻止一切外部网络请求。
     - **进程熔断**：采用 `subprocess.Popen` 挂载 `timeout=60` 参数，超时抛出 `TimeoutExpired` 异常。
  2. `plot_generator(code: str, session_id: str)`：
     - **后端锁定**：自动在代码首行注入 `import matplotlib; matplotlib.use('Agg')`。
     - **数据拦截**：重写 `plt.savefig`，将其定向拦截至内存 `BytesIO` 缓冲区并转为完整的 base64 编码，在 stdout 中以 `PLOT_BASE64_START` 标签包裹包裹。
     - **实时转译**：异步调用轻量级 LLM，输入用户绘图代码与执行结果，自动生成 `plot_description`（图表类型、趋势走向、拐点与峰值数值描述）。
  3. `web_search(query: str, max_results: int = 3)`：
     - 调用 Tavily API 检索赛题相关实时背景或物理常数。
- **数据流截断优化**：ReAct 循环执行过程中，MCP 工具向大模型上下文返回的图片 base64 会被强制截断为 `"[IMAGE DATA TRUNCATED]"` 伪数据，防止大模型因上下文过载崩溃。在四阶段节点执行完毕后，由系统调用私有方法 `_get_real_image_b64()` 在沙箱内复现代码并捞取完整的 base64 数据交付给前端。
- **异常回落机制**：若某小问经历 3 次重试（`MAX_RETRY`）依然抛出 `stderr`，Agent 会结束当前小问循环，将当前收集到的部分结果挂载，并将 `needs_review` 状态标志硬性置为 `True`。

### 3.4 Writer Agent (`agents/writer.py`)

- **输入**：接收由 Pipeline 调用 `build_writer_context` 处理后的无损压缩上下文。

- **上下文数据治理架构 (`build_writer_context`)**：

  该函数在数据流进入 Writer 之前清洗掉 Coder 运行产生的冗余调试日志，强行构造并提取出 `abstract_anchors`（摘要锚点）：

  Python

  ```
  return {
      "background": analyst_out["output"]["background"],
      "objectives": analyst_out["output"]["objectives"],
      "constraints": analyst_out["output"]["constraints"],
      "models": [{"name": m["name"], "reason": m["reason"]} for m in modeler_out["output"]["recommended_models"]],
      "assumptions": modeler_out["output"]["assumptions"],
      "num_results": coder_out["output"]["numerical_results"],
      "numerical_analysis": coder_out["output"]["numerical_analysis"],
      "plot_description": coder_out["output"]["plot_description"],
      "image_base64": coder_out["output"]["image_base64"],
      "abstract_anchors": {
          "model_names": [m["name"] for m in modeler_out["output"]["recommended_models"]],
          "key_numbers": coder_out["output"]["numerical_results"], 
          "constraints_met": coder_out["output"]["needs_review"] is False
      }
  }
  ```

- **双轨编译模式**：

  - **多模态路径**：检测到 `WRITER_MODEL` 位于多模态集合中且 `image_base64` 存在，系统会将图片转化为标准的 `SystemMessage` 的 `image_url` 多模态结构，联同 `numerical_analysis` 统一塞入视觉大模型，完成高度图文互动的论证。
  - **纯文本降级路径**：若不满足上述条件，系统自动回落至纯文本模式，用 `plot_description` 的文字描述物理替换掉图片数据，配合数值逻辑进行推导写作。

- **章节输出标准**：

  1. **摘要（`abstract`）**：300~500字。系统在 System Prompt 层施加绝对约束：**必须完整且毫无修改地包含 `abstract_anchors` 里的所有模型名称以及带单位的最终数值**，否则无法通过后置校验层。
  2. **建模假设（`assumptions_section`）**：润色为带标准编号的严谨数理假设列表。
  3. **结果分析（`result_analysis`）**：500~800字，深度绑定数值之间的逻辑关联。

## 四、 Pipeline 编排拓扑与容错机制 (`graph/pipeline.py`)

系统使用 **LangGraph 0.3.21** 的有向状态机全面替换了原定的独立协调智能体节点。整个管线的状态流转通过继承自 `TypedDict` 的 `GraphState` 统一托管。

### 4.1 节点拓扑与带病运行控制

```
[Start] ──► analyst_node ──► modeler_node ──► coder_node ──► writer_node ──► [End]
               │                │               │               │
               └────────────────┴───────┬───────┴───────────────┘
                                        ▼ (若触发 Exception)
                           [_safe_run 拦截器]
                           - 当前节点置为 {}
                           - 错误写入 error_log 
                           - needs_review = True
                           - 流程强行向后推进
```

- **节点包装器设计**：每个节点函数（如 `coder_node(state)`）统一由底层的 `_safe_run` 上下文管理器包裹。

- **降级容错流转代码逻辑**：

  Python

  ```
  def _safe_run(node_func, state: GraphState, stage_name: str) -> dict:
      try:
          return node_func(state)
      except Exception as e:
          import traceback
          error_msg = f"Stage [{stage_name}] failed: {str(e)}\n{traceback.format_exc()}"
          updated_errors = state.get("error_log", []) + [error_msg]
          # 流程绝不中断，置空当前结果，标记风险，强行向后流转
          return {
              f"{stage_name}_result": {"output": {}, "agent": stage_name},
              "error_log": updated_errors,
              "needs_review": True,
              "current_stage": stage_name
          }
  ```

## 五、 前端交互设计 (`app/app.py`)

前端基于 **Gradio 6.14.0** 架构，通过高度抽象的回调函数实现多标签页数据的流式即时渲染。

### 5.1 界面布局与组件映射规范

右侧 5 大 Tab 页通过 `gr.State` 统一维护管线状态，与后端数据结构形成高精度映射：

- **问题分析 Tab**：

  使用三个 `gr.Dataframe(interactive=False)` 分别挂载 Analyst 返回的 `objectives`、`constraints` 和 `key_variables` 字符串数组，实现无缝表格化。

- **建模方案 Tab**：

  内置一个 `gr.Dataframe`，通过辅助转换函数 `_models_to_df` 动态提取 `recommended_models`，显式锁定表格列名：

  `pd.DataFrame(models)[["name", "applicable_to", "reason", "limitation", "reference_source"]]`

- **求解代码 Tab**：

  左侧通过 `gr.JSON` 完整透视 `numerical_results` 核心数值字典。右侧利用 `gr.Markdown` 渲染由 `_build_code_markdown` 格式化包裹的 Python 核心源码。图像区域使用 `gr.HTML` 渲染经过 PIL 解码的 HTML 图片组件。

- **论文写作 Tab**：

  分开挂载三个核心 `gr.Textbox(show_copy_button=True)` 分别展示 `abstract`、`assumptions_section` 和 `result_analysis`。底部绑定 `gr.Button` 触发 `_export_markdown` 函数，直接将系统状态打包装载，导出为合规的本地 Markdown 文档。

- **运行日志 Tab**：

  顶端部署包含 HTML 关键帧渲染的进度条组件 `_progress_html`，下方使用 `gr.Textbox` 实时流式流出状态机节点推进日志与错误追溯栈。

### 5.2 非阻塞式人工干预（Human-in-the-Loop）

为了给予参赛人员对自动化链路的绝对干预权，在“问题分析”、“建模方案”、“求解代码”三大 Tab 页下方均内嵌了折叠式干预面板（`gr.Accordion`）：

```
[用户在 Gradio 前端修改数据] 
          │
          ▼ 点击 "确认修改并从此节点重跑" 
[封装 override 字典] ──► 注入 human_feedback 
          │
          ▼ 调用 run_pipeline_stream(..., initial_state=current_state)
[有向状态机动态剪枝] ──► 跳过已完成节点 ──► 从指定断点加载 override ──► 流式向后推进
```

1. **用户覆盖接管**：干预面板中的 Dataframe 或 Textbox 组件默认开启可编辑状态（`interactive=True`），用户可直接在一键复制的大模型输出基础上进行增加、删减或数据修正。

2. **流式重跑控制 (`rerun_from_X`)**：

   以 `rerun_from_modeler` 为例，当前端触发重跑按钮时，前端事件会立刻将用户编辑后的模型表格重新格式化为 `recommended_models` 结构，写入 `state["human_feedback"]["modeler_override"]` 字典，并更新 `state["current_stage"] = "analyst"`。

3. **断点续跑控制**：

   后台调用 `run_pipeline_stream` 接口时，有向图状态机检测到传入的 `initial_state` 的 `current_stage` 进度，会自动跳过前置的 `analyst_node` 和 `modeler_node`，直接把用户的覆盖字典作为 Modeler 的节点最终输出注入到 `GraphState` 中，并强制唤醒 `coder_node` 往下游流式推进，在保障非阻塞式实时交互的同时，完全避免了前置 Token 的重复消耗与运行等待。
