"""BM25 检索：jieba 分词 + 领域词典。过滤下推——先按城市/有效性筛出
语料子集，再在子集上重算 IDF 打分，避免 top_k 被无效文档挤占。"""

from dataclasses import replace
from pathlib import Path

import jieba
from rank_bm25 import BM25Plus

from policy_compass.models import Chunk


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], userdict: Path | None = None):
        if userdict and userdict.exists():
            jieba.load_userdict(str(userdict))
        self.chunks = chunks
        # 预分词一次，检索时只做子集组装
        self._tokens = [list(jieba.cut(c.text)) for c in chunks]
        self._subset_cache: dict[tuple[str | None, bool], tuple[list[int], BM25Plus]] = {}

    def _get_subset(
        self, city: str | None, include_expired: bool
    ) -> tuple[list[int], BM25Plus] | None:
        cache_key = (city, include_expired)
        if cache_key not in self._subset_cache:
            idx = [
                i
                for i, c in enumerate(self.chunks)
                if (city is None or c.city == city) and (include_expired or c.validity == "有效")
            ]
            if not idx:
                return None
            self._subset_cache[cache_key] = (idx, BM25Plus([self._tokens[i] for i in idx]))
        return self._subset_cache[cache_key]

    def search(
        self, query: str, city: str | None = None, include_expired: bool = False, top_k: int = 20
    ) -> list[Chunk]:
        subset = self._get_subset(city, include_expired)
        if not subset:
            return []
        idx, bm25 = subset
        scores = bm25.get_scores(list(jieba.cut(query)))
        ranked = sorted(zip(idx, scores, strict=True), key=lambda p: p[1], reverse=True)[:top_k]
        return [replace(self.chunks[i], score=float(s)) for i, s in ranked if s > 0]
