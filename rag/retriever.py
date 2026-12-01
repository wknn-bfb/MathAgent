"""
rag/retriever.py — 检索接口

对外暴露两个函数：
  multi_query_retrieve(objectives, collection_name)  → Analyst Agent 使用
  hybrid_retrieve(query, collection_name)            → Modeler Agent 使用

内部工具函数：
  rrf_merge(vec_results, bm25_results, k)           → RRF 融合排序
  load_bm25()                                        → 懒加载 BM25 索引
  get_collection(name)                               → 懒加载 ChromaDB Collection
"""

import os
import pickle
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from rag.tokenizer import tokenize as _tokenize

# Collection 名称常量（与 ingest.py 保持一致）
COLLECTION_PROBLEMS = "cumcm_problems"
COLLECTION_PAPERS   = "cumcm_papers"


def resolve_embed_model_source(model_name: str) -> str:
    """
    Prefer locally cached HuggingFace snapshot to avoid 10-minute online HEAD retries
    when huggingface.co is unreachable.
    """
    if Path(model_name).exists():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        return model_name
    try:
        from huggingface_hub import snapshot_download

        local_dir = snapshot_download(model_name, local_files_only=True)
        if local_dir and Path(local_dir).exists():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            return str(local_dir)
    except Exception:
        pass
    return model_name


# ── 懒加载：ChromaDB ─────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_embed_fn():
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    model_source = resolve_embed_model_source(config.EMBED_MODEL)
    return SentenceTransformerEmbeddingFunction(
        model_name=model_source,
        device=device,
    )


@lru_cache(maxsize=1)
def _get_chroma_client() -> chromadb.PersistentClient:
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    return chromadb.PersistentClient(
        path=config.CHROMA_PERSIST_DIR,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_collection(collection_name: str):
    client = _get_chroma_client()
    embed_fn = _get_embed_fn()
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )


# ── 懒加载：BM25 索引 ────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_bm25() -> dict:
    """
    返回结构：
    {
      "problems": {"index": BM25Okapi, "corpus": [...], "metas": [...]},
      "papers":   {"index": BM25Okapi, "corpus": [...], "metas": [...]},
    }
    """
    if not Path(config.BM25_INDEX_PATH).exists():
        raise FileNotFoundError(
            f"BM25 索引文件不存在：{config.BM25_INDEX_PATH}\n"
            f"请先运行：python rag/ingest.py"
        )
    with open(config.BM25_INDEX_PATH, "rb") as f:
        return pickle.load(f)


def _bm25_key(collection_name: str) -> str:
    return "problems" if collection_name == COLLECTION_PROBLEMS else "papers"


# ── RRF 融合 ─────────────────────────────────────────────────────────────────

def rrf_merge(
    vec_hits: list[dict],
    bm25_hits: list[dict],
    k: int = None,
    top_n: int = None,
) -> list[dict]:
    """
    Reciprocal Rank Fusion。
    输入：两个已排序的 hit 列表，每个 hit = {"text":..., "metadata":..., "score":...}
    输出：融合后排序的 hit 列表，附带 rrf_score 字段。
    """
    if k is None:
        k = config.BM25_RRF_K
    if top_n is None:
        top_n = config.RAG_TOP_K

    scores: dict[str, float] = {}
    hit_map: dict[str, dict] = {}

    for rank, hit in enumerate(vec_hits):
        key = _hit_key(hit)
        scores[key]  = scores.get(key, 0) + 1 / (k + rank + 1)
        hit_map[key] = hit

    for rank, hit in enumerate(bm25_hits):
        key = _hit_key(hit)
        scores[key]  = scores.get(key, 0) + 1 / (k + rank + 1)
        if key not in hit_map:
            hit_map[key] = hit

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    results = []
    for key, rrf_score in ranked[:top_n]:
        hit = dict(hit_map[key])
        hit["rrf_score"] = round(rrf_score, 6)
        results.append(hit)
    return results


def _hit_key(hit: dict) -> str:
    """用 source + 文本前 30 字作为去重 key"""
    src  = hit.get("metadata", {}).get("source", "")
    text = hit.get("text", "")[:30]
    return f"{src}||{text}"


# ── 向量检索（内部使用）───────────────────────────────────────────────────────

def _vector_search(query: str, collection_name: str, top_k: int = None) -> list[dict]:
    """
    单次向量检索，过滤低于 RAG_THRESHOLD 的结果。
    返回 hit 列表，每个 hit = {"text":..., "metadata":..., "score":...}
    """
    if top_k is None:
        top_k = config.RAG_TOP_K

    collection = get_collection(collection_name)
    query_text = query
    if "bge" in config.EMBED_MODEL.lower() and "zh" in config.EMBED_MODEL.lower():
        query_text = f"为这个句子生成表示以用于检索相关文章：{query}"
    results = collection.query(
        query_texts=[query_text],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        # ChromaDB cosine distance → similarity = 1 - distance
        similarity = 1.0 - dist
        if similarity >= config.RAG_THRESHOLD:
            hits.append({"text": doc, "metadata": meta, "score": round(similarity, 4)})
    return hits


# ── BM25 检索（内部使用）─────────────────────────────────────────────────────

def _bm25_search(query: str, collection_name: str, top_k: int = None) -> list[dict]:
    """BM25 关键词检索，返回 hit 列表"""
    if top_k is None:
        top_k = config.RAG_TOP_K

    bm25_data = _load_bm25()
    key       = _bm25_key(collection_name)
    index     = bm25_data[key]["index"]
    corpus    = bm25_data[key]["corpus"]
    metas     = bm25_data[key]["metas"]

    tokenized = _tokenize(query)
    scores    = index.get_scores(tokenized)

    ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    hits = []
    for i in ranked_idx:
        if scores[i] > 0:
            hits.append({
                "text":     corpus[i],
                "metadata": metas[i],
                "score":    round(float(scores[i]), 4),
            })
    return hits


# ── 对外接口 1：Multi-Query Retrieval（供 Analyst Agent 使用）────────────────

def multi_query_retrieve(
    objectives: list[str],
    collection_name: str = COLLECTION_PROBLEMS,
) -> list[dict]:
    """
    按小问目标列表分别检索，合并去重，返回最相关片段。

    参数：
        objectives:       Analyst Agent 拆解出的各小问目标列表
        collection_name:  默认检索赛题库

    返回：
        hit 列表，每个 hit = {
            "text":     片段文本（含标题上下文前缀）,
            "metadata": {"year", "question", "type", "source", "index"},
            "score":    向量相似度 (0~1),
        }
        按 score 降序，已去重，数量 <= RAG_TOP_K * len(objectives)（去重后）
    """
    seen: set[str] = set()
    all_hits: list[dict] = []

    for obj in objectives:
        hits = _vector_search(obj, collection_name, top_k=config.RAG_TOP_K)
        for hit in hits:
            key = _hit_key(hit)
            if key not in seen:
                seen.add(key)
                all_hits.append(hit)

    # 按相似度降序重排
    all_hits.sort(key=lambda h: h["score"], reverse=True)
    return all_hits


# ── 对外接口 2：Hybrid Search（供 Modeler Agent 使用）───────────────────────

def hybrid_retrieve(
    query: str,
    collection_name: str = COLLECTION_PAPERS,
) -> list[dict]:
    """
    向量检索 + BM25 检索，RRF 融合排序。
    适合数学术语精准匹配场景（如"层次分析法"、"整数规划"）。

    参数：
        query:            检索查询字符串
        collection_name:  默认检索论文库

    返回：
        hit 列表，每个 hit = {
            "text":      片段文本,
            "metadata":  {"year", "question", "type", "source", "index"},
            "score":     向量相似度（来自向量检索的原始分；BM25-only 片段为 0）,
            "rrf_score": RRF 融合分数,
        }
        按 rrf_score 降序，数量 <= RAG_TOP_K
    """
    vec_hits   = _vector_search(query, collection_name, top_k=config.RAG_TOP_K)
    bm25_hits  = _bm25_search(query,  collection_name, top_k=config.RAG_TOP_K)
    merged     = rrf_merge(vec_hits, bm25_hits)
    return merged


# ── 便捷打印（调试用）────────────────────────────────────────────────────────

def print_hits(hits: list[dict], title: str = "检索结果"):
    print(f"\n{'='*60}")
    print(f"  {title}  ({len(hits)} 条)")
    print(f"{'='*60}")
    for i, hit in enumerate(hits, 1):
        m = hit.get("metadata", {})
        score_str = (
            f"rrf={hit['rrf_score']:.4f}"
            if "rrf_score" in hit
            else f"sim={hit['score']:.4f}"
        )
        print(f"\n[{i}] {m.get('source','')} ({m.get('type','')})  {score_str}")
        print(f"    {hit['text'][:150].replace(chr(10),' ')}{'...' if len(hit['text'])>150 else ''}")
