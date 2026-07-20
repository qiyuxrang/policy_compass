"""检索总编排：双路（BM25 + 稠密）过滤下推召回 → RRF → 重排。
Embedding 不可用时降级 BM25-only；重排降级在 rerank 模块内处理。
返回 (chunks, degraded 事件列表) 供 SSE 显式暴露。"""

import asyncio

from policy_compass.models import Chunk
from policy_compass.retrieval.dense import dense_search
from policy_compass.retrieval.embedder import embed_query
from policy_compass.retrieval.fusion import rrf
from policy_compass.retrieval.rerank import rerank_chunks

RECALL_K = 20  # 双路各自召回数
FINAL_K = 5  # 重排后返回数


class Retriever:
    def __init__(self, bm25, milvus):
        self.bm25 = bm25
        self.milvus = milvus

    async def retrieve(
        self, query: str, city: str | None = None, include_expired: bool = False
    ) -> tuple[list[Chunk], list[dict]]:
        kw = {"city": city, "include_expired": include_expired}

        async def _dense_recall() -> tuple[list[Chunk], list[dict]]:
            try:
                vec = await embed_query(query)
                return await dense_search(self.milvus, vec, top_k=RECALL_K, **kw), []
            except Exception:
                return [], [{"component": "embedding", "reason": "unavailable"}]

        sparse_task = asyncio.to_thread(self.bm25.search, query, top_k=RECALL_K, **kw)
        sparse, (dense, degraded) = await asyncio.gather(sparse_task, _dense_recall())

        by_id = {c.chunk_id: c for c in sparse}
        by_id.update({c.chunk_id: c for c in dense})
        fused_ids = rrf([c.chunk_id for c in sparse], [c.chunk_id for c in dense])
        candidates = [by_id[i] for i in fused_ids][:RECALL_K]
        final, rerank_degraded = await rerank_chunks(query, candidates, top_n=FINAL_K)
        degraded.extend(rerank_degraded)
        return final, degraded
