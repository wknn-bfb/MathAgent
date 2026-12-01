"""
rag/tokenizer.py — 数学建模领域中文分词器（ingest 与 retriever 共用）

结合 jieba 分词、数学建模专业词典与停用词过滤，
提升 BM25 对专有名词（如“层次分析法”、“多目标规划”、“GM(1,1)”）的命中精度。
"""
from __future__ import annotations

import re
from functools import lru_cache

import jieba

# 数学建模高频专业术语词典（防止被常规分词切碎）
DOMAIN_TERMS = [
    "层次分析法", "整数规划", "线性规划", "非线性规划", "动态规划",
    "多目标规划", "多目标优化", "混合整数规划", "双层规划", "目标规划",
    "粒子群算法", "遗传算法", "模拟退火", "蚁群算法", "禁忌搜索",
    "启发式算法", "蒙特卡洛", "元胞自动机", "灰色预测", "灰色关联",
    "灰色关联度", "时间序列", "随机森林", "支持向量机", "神经网络",
    "深度学习", "主成分分析", "因子分析", "聚类分析", "判别分析",
    "熵权法", "模糊综合评价", "TOPSIS", "数据包络分析", "排队论",
    "图论", "最短路径", "最小生成树", "最大流", "旅行商问题",
    "灵敏度分析", "稳定性分析", "鲁棒性", "微分方程", "偏微分方程",
    "有限元", "龙格库塔", "最小二乘法", "回归分析", "逻辑回归",
    "岭回归", "马尔可夫链", "博弈论", "卡尔曼滤波", "插值拟合",
    "相关性分析", "协方差矩阵", "定日镜场", "光学效率", "主动反射面",
    "无源定位", "NSGA-II", "ARIMA", "LSTM", "XGBoost", "LightGBM",
]

STOPWORDS = {
    "的", "了", "在", "是", "和", "与", "及", "或", "对", "为", "以",
    "由", "从", "到", "按", "将", "把", "被", "给", "向", "于", "之",
    "中", "上", "下", "内", "外", "等", "并", "且", "而", "但", "若",
    "如", "则", "其", "该", "此", "各", "每", "某", "一", "二", "三",
    "一个", "一种", "进行", "通过", "根据", "利用", "采用", "建立",
    "问题", "模型", "方法", "结果", "分析", "计算", "求解", "研究",
    "the", "and", "of", "to", "in", "for", "with", "on", "by", "is",
    "are", "as", "an", "a", "be", "that", "this", "from",
}


@lru_cache(maxsize=1)
def _init_jieba() -> bool:
    for term in DOMAIN_TERMS:
        jieba.add_word(term, freq=10000)
    return True


def tokenize(text: str) -> list[str]:
    """
    对中文/英文/公式混合文本做领域分词，返回规范化词元列表。
    """
    if not text:
        return []
    _init_jieba()

    # 抽取复合缩写词（如 GM(1,1), NSGA-II, k-means）保留完整匹配
    special_tokens = [
        m.group(0).lower()
        for m in re.finditer(r"[A-Za-z]+(?:[-_][A-Za-z0-9]+|\([0-9,]+\))+", text)
    ]

    raw_tokens = jieba.cut_for_search(text)
    tokens: list[str] = []
    for tok in raw_tokens:
        tok = tok.strip().lower()
        if not tok:
            continue
        # 过滤纯标点符号
        if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", tok):
            continue
        if tok in STOPWORDS:
            continue
        # 过滤单个数字或孤立单字停用词，保留有意义的英文/中文词
        if len(tok) == 1 and tok.isdigit():
            continue
        tokens.append(tok)

    tokens.extend(special_tokens)
    return tokens
