"""
rag/ingest.py — PDF 解析、分块、向量化入库，同步构建 BM25 索引

使用方式：
    cd MathAgent
    python rag/ingest.py               # 全量入库（赛题 + 论文）
    python rag/ingest.py --type problems   # 只入库赛题
    python rag/ingest.py --type papers     # 只入库论文
    python rag/ingest.py --reset       # 清空后重新入库
"""

import argparse
import os
import pickle
import re
import shutil
import sys
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# 把项目根目录加到路径，方便 import config
sys.path.insert(0, str(Path(__file__).parent.parent))
import config

import fitz  # PyMuPDF
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from rank_bm25 import BM25Okapi
from rag.tokenizer import tokenize


# ── 常量 ────────────────────────────────────────────────────────────────────
COLLECTION_PROBLEMS = "cumcm_problems"
COLLECTION_PAPERS   = "cumcm_papers"

MIN_CHUNK_LEN  = 50    # 过短的段落丢弃（字符数）
MAX_CHUNK_TOKENS = 512  # 超长段落截断（近似按字符，中文约 1 char ≈ 1 token）


# ── PDF 解析与分块 ────────────────────────────────────────────────────────────

def parse_filename(filename: str) -> dict:
    """
    从文件名解析元数据，支持以下格式：
      赛题：2021A.pdf  2021A题目.pdf  2021_A.pdf
      论文：2021A_paper1.pdf  2021A_论文1.pdf  2021A_1.pdf
    返回：{"year": "2021", "question": "A", "type": "problem"/"paper", "index": "1"/""}
    """
    name = Path(filename).stem  # 去掉扩展名

    # 提取年份和题号（必须有）
    m = re.search(r"(\d{4})[_\-\s]?([A-Fa-f])", name)
    if not m:
        return {}

    year     = m.group(1)
    question = m.group(2).upper()

    # 判断是题目还是论文：文件名含 paper/论文/essay 或有序号后缀视为论文
    rest = name[m.end():].lower()
    is_paper = any(kw in rest for kw in ["paper", "论文", "essay"]) or re.search(r"[_\-]\d+$", rest)
    doc_type = "paper" if is_paper else "problem"

    # 论文序号
    idx_m = re.search(r"(\d+)$", rest)
    index = idx_m.group(1) if idx_m else "1"

    return {
        "year": year,
        "question": question,
        "type": doc_type,
        "index": index,
        "source": f"{year}-{question}",  # 统一引用 key，如 "2021-A"
    }


def extract_chunks(pdf_path: str, meta: dict) -> list[dict]:
    """
    用 PyMuPDF 提取 PDF 文本，按段落分块。
    分块策略：
      - 以空行（连续两个换行）为段落边界
      - 保留前一个标题作为上下文前缀
      - 过滤 < MIN_CHUNK_LEN 的碎片
      - 超过 MAX_CHUNK_TOKENS 的段落按句子二次切分
    """
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text("text") + "\n"
    doc.close()

    # 按空行切段落
    raw_paragraphs = re.split(r"\n{2,}", full_text.strip())

    chunks   = []
    last_title = ""

    for para in raw_paragraphs:
        para = para.strip().replace("\n", " ")  # 合并段内换行
        if not para:
            continue

        # 简单标题识别（短句 + 无标点结尾，或以"第"、数字开头）
        is_title = (
            len(para) < 40
            and not re.search(r"[，。；：！？,;!?]$", para)
        )
        if is_title:
            last_title = para
            continue  # 标题本身不入库，作为下一段的前缀

        if len(para) < MIN_CHUNK_LEN:
            continue

        # 超长段落按句子二次切分
        if len(para) > MAX_CHUNK_TOKENS:
            sentences = re.split(r"(?<=[。！？.!?])", para)
            buf = ""
            for sent in sentences:
                if len(buf) + len(sent) <= MAX_CHUNK_TOKENS:
                    buf += sent
                else:
                    if len(buf) >= MIN_CHUNK_LEN:
                        chunks.append(_make_chunk(buf, last_title, meta))
                    buf = sent
            if len(buf) >= MIN_CHUNK_LEN:
                chunks.append(_make_chunk(buf, last_title, meta))
        else:
            chunks.append(_make_chunk(para, last_title, meta))

    return chunks


def _make_chunk(text: str, title_context: str, meta: dict) -> dict:
    """构造单个 chunk 字典"""
    content = f"[{title_context}] {text}" if title_context else text
    return {
        "text": content,
        "metadata": {
            "year":     meta.get("year", ""),
            "question": meta.get("question", ""),
            "type":     meta.get("type", ""),
            "source":   meta.get("source", ""),
            "index":    meta.get("index", ""),
        }
    }


# ── ChromaDB + BM25 入库 ─────────────────────────────────────────────────────

def get_chroma_client() -> chromadb.PersistentClient:
    from chromadb.config import Settings as ChromaSettings

    os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    return chromadb.PersistentClient(
        path=config.CHROMA_PERSIST_DIR,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_embed_fn():
    from rag.retriever import resolve_embed_model_source

    model_source = resolve_embed_model_source(config.EMBED_MODEL)
    print(f"  加载 Embedding 模型：{model_source}")
    return SentenceTransformerEmbeddingFunction(
        model_name=model_source,
        device="cuda" if _has_cuda() else "cpu",
    )


def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def ingest_directory(
    pdf_dir: str,
    collection_name: str,
    client: chromadb.PersistentClient,
    embed_fn,
    reset: bool = False,
) -> list[dict]:
    """
    扫描目录下所有 PDF，解析分块，批量写入 ChromaDB。
    返回所有 chunks 列表，供后续构建 BM25 索引。
    """
    if reset and client.list_collections():
        try:
            client.delete_collection(collection_name)
            print(f"  已清空 Collection: {collection_name}")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    pdf_files = sorted(Path(pdf_dir).glob("*.pdf"))
    if not pdf_files:
        print(f"  ⚠️  {pdf_dir} 下未找到 PDF 文件，跳过")
        return []

    all_chunks = []
    skipped_name:    list[str] = []          # 文件名不符合规范
    skipped_content: list[str] = []          # 文件名 OK 但提取不到有效内容
    skipped_error:   list[tuple] = []        # 解析时抛出异常

    for pdf_path in pdf_files:
        # ── 1. 文件名解析 ──────────────────────────────────────────
        meta = parse_filename(pdf_path.name)
        if not meta:
            skipped_name.append(pdf_path.name)
            continue

        # ── 2. PDF 内容提取 ────────────────────────────────────────
        try:
            chunks = extract_chunks(str(pdf_path), meta)
        except Exception as e:
            skipped_error.append((pdf_path.name, str(e)))
            continue

        if not chunks:
            skipped_content.append(pdf_path.name)
            continue

        # ── 3. 写入 ChromaDB ───────────────────────────────────────
        ids       = [f"{meta['source']}_{meta['index']}_{i}" for i, _ in enumerate(chunks)]
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]

        # 去重：已存在的 id 跳过（增量入库时不重复写入）
        existing = set(collection.get(ids=ids)["ids"])
        new_mask = [i for i, cid in enumerate(ids) if cid not in existing]

        if new_mask:
            collection.add(
                ids       =[ids[i] for i in new_mask],
                documents =[documents[i] for i in new_mask],
                metadatas =[metadatas[i] for i in new_mask],
            )

        all_chunks.extend(chunks)
        print(f"  ✓ {pdf_path.name}  →  {len(chunks)} chunks"
              f"  (新增 {len(new_mask)}，已有 {len(chunks)-len(new_mask)})")

    # ── 汇总跳过情况 ───────────────────────────────────────────────
    if skipped_name:
        print(f"\n  ⚠️  文件名不符合规范（无法解析年份/题号），已跳过 {len(skipped_name)} 个：")
        for name in skipped_name:
            print(f"       • {name}")
        print(f"      → 文件名应符合格式：2021A.pdf / 2021A_paper1.pdf")

    if skipped_content:
        print(f"\n  ⚠️  文件名正常但提取不到有效文本块，已跳过 {len(skipped_content)} 个：")
        for name in skipped_content:
            print(f"       • {name}")
        print(f"      → 可能是扫描版 PDF（纯图片），需 OCR 处理后重新入库")

    if skipped_error:
        print(f"\n  ❌  解析时发生异常，已跳过 {len(skipped_error)} 个：")
        for name, err in skipped_error:
            print(f"       • {name}：{err}")

    total = collection.count()
    print(f"  Collection [{collection_name}] 当前共 {total} 条记录\n")
    return all_chunks


def build_bm25_index(problems_chunks: list[dict], papers_chunks: list[dict]):
    """
    构建两个 BM25 索引（赛题 / 论文），序列化为 pkl 文件。
    BM25 分词：使用 rag.tokenizer.tokenize（jieba + 数学建模领域词典）。
    """
    def _build(chunks: list[dict], label: str) -> dict:
        corpus = [c["text"] for c in chunks]
        metas  = [c["metadata"] for c in chunks]
        tokenized = [tokenize(t) for t in corpus]
        index  = BM25Okapi(tokenized)
        print(f"  BM25 [{label}] 建立完成，语料 {len(corpus)} 条")
        return {"index": index, "corpus": corpus, "metas": metas}

    data = {
        "problems": _build(problems_chunks, COLLECTION_PROBLEMS),
        "papers":   _build(papers_chunks,   COLLECTION_PAPERS),
    }

    os.makedirs(os.path.dirname(config.BM25_INDEX_PATH) or ".", exist_ok=True)
    with open(config.BM25_INDEX_PATH, "wb") as f:
        pickle.dump(data, f)
    print(f"  BM25 索引已保存至 {config.BM25_INDEX_PATH}\n")


# ── CLI 入口 ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MathAgent RAG 入库工具")
    parser.add_argument("--type",  choices=["problems", "papers", "all"], default="all")
    parser.add_argument("--reset", action="store_true", help="清空 Collection 后重新入库")
    args = parser.parse_args()

    print("=" * 60)
    print("MathAgent RAG 入库")
    print("=" * 60)

    if args.reset and args.type == "all" and os.path.exists(config.CHROMA_PERSIST_DIR):
        shutil.rmtree(config.CHROMA_PERSIST_DIR, ignore_errors=True)
        print(f"  已重置持久化向量库目录：{config.CHROMA_PERSIST_DIR}")

    client   = get_chroma_client()
    embed_fn = get_embed_fn()

    problems_chunks = []
    papers_chunks   = []

    if args.type in ("problems", "all"):
        print(f"\n📄 入库赛题：{config.PROBLEMS_DIR}")
        problems_chunks = ingest_directory(
            config.PROBLEMS_DIR, COLLECTION_PROBLEMS, client, embed_fn, args.reset
        )

    if args.type in ("papers", "all"):
        print(f"\n📄 入库论文：{config.PAPERS_DIR}")
        papers_chunks = ingest_directory(
            config.PAPERS_DIR, COLLECTION_PAPERS, client, embed_fn, args.reset
        )

    # 若两个都跑了才重建完整 BM25；只跑一个则尝试加载已有数据合并
    if problems_chunks or papers_chunks:
        print("\n🔧 构建 BM25 索引")

        # 若只更新了一侧，从已有 pkl 加载另一侧语料
        if os.path.exists(config.BM25_INDEX_PATH):
            with open(config.BM25_INDEX_PATH, "rb") as f:
                old = pickle.load(f)
            if not problems_chunks:
                problems_chunks = [
                    {"text": t, "metadata": m}
                    for t, m in zip(old["problems"]["corpus"], old["problems"]["metas"])
                ]
            if not papers_chunks:
                papers_chunks = [
                    {"text": t, "metadata": m}
                    for t, m in zip(old["papers"]["corpus"], old["papers"]["metas"])
                ]

        build_bm25_index(problems_chunks, papers_chunks)

    print("✅ 入库完成")


if __name__ == "__main__":
    main()