"""
tests/test_tokenizer.py — Step B 领域分词与 RAG 配置单元测试（离线快速）
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from rag.tokenizer import tokenize


class TestDomainTokenizer(unittest.TestCase):
    def test_preserves_math_modeling_terms(self):
        tokens = tokenize("采用层次分析法与多目标规划结合遗传算法求解")
        self.assertIn("层次分析法", tokens)
        self.assertIn("多目标规划", tokens)
        self.assertIn("遗传算法", tokens)

    def test_preserves_composite_acronyms(self):
        tokens = tokenize("基于 GM(1,1) 灰色预测与 NSGA-II 帕累托优化")
        self.assertIn("gm(1,1)", tokens)
        self.assertIn("nsga-ii", tokens)
        self.assertIn("灰色预测", tokens)

    def test_filters_stopwords_and_punctuation(self):
        tokens = tokenize("这是一个的，。模型！问题？")
        self.assertNotIn("的", tokens)
        self.assertNotIn("，", tokens)
        self.assertNotIn("模型", tokens)

    def test_config_uses_bge_small_zh(self):
        self.assertIn("bge-small-zh", config.EMBED_MODEL)


if __name__ == "__main__":
    unittest.main(verbosity=2)
