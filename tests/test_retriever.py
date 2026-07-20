import asyncio
import time

import pytest

from policy_compass.models import Chunk
from policy_compass.retrieval.retriever import Retriever


def _chunk(cid):
    return Chunk(
        chunk_id=cid,
        text=f"[T·{cid}·第一条] 内容",
        city="测试市",
        doc_no=cid.split("-")[0],
        doc_title="T",
        article_no="第一条",
        validity="有效",
    )


class FakeBM25:
    def search(self, query, city=None, include_expired=False, top_k=20):
        return [_chunk("A-0"), _chunk("B-0")]


@pytest.fixture
def retriever(monkeypatch):
    r = Retriever(bm25=FakeBM25(), milvus=object())

    async def fake_embed(q):
        return [0.0] * 4

    async def fake_dense(client, vec, **kw):
        return [_chunk("B-0"), _chunk("C-0")]

    async def fake_rerank(q, chunks, top_n=5):
        return chunks[:top_n], []

    monkeypatch.setattr("policy_compass.retrieval.retriever.embed_query", fake_embed)
    monkeypatch.setattr("policy_compass.retrieval.retriever.dense_search", fake_dense)
    monkeypatch.setattr("policy_compass.retrieval.retriever.rerank_chunks", fake_rerank)
    return r


async def test_fusion_prefers_double_hit(retriever):
    chunks, degraded = await retriever.retrieve("补贴")
    assert chunks[0].chunk_id == "B-0"  # 双路命中 RRF 靠前
    assert degraded == []


async def test_embed_down_degrades_to_bm25(retriever, monkeypatch):
    async def boom(q):
        raise RuntimeError("embed down")

    monkeypatch.setattr("policy_compass.retrieval.retriever.embed_query", boom)
    chunks, degraded = await retriever.retrieve("补贴")
    assert [c.chunk_id for c in chunks][:2] == ["A-0", "B-0"]
    assert degraded == [{"component": "embedding", "reason": "unavailable"}]


async def test_rerank_failure_is_exposed(retriever, monkeypatch):
    async def degraded_rerank(q, chunks, top_n=5):
        return chunks[:top_n], [{"component": "rerank", "reason": "unavailable"}]

    monkeypatch.setattr("policy_compass.retrieval.retriever.rerank_chunks", degraded_rerank)
    _, degraded = await retriever.retrieve("补贴")
    assert degraded == [{"component": "rerank", "reason": "unavailable"}]


async def test_sparse_and_dense_recall_run_concurrently(monkeypatch):
    class SlowBM25:
        def search(self, query, city=None, include_expired=False, top_k=20):
            time.sleep(0.15)
            return [_chunk("A-0")]

    async def slow_embed(q):
        await asyncio.sleep(0.15)
        return [0.0] * 4

    async def fake_dense(client, vec, **kw):
        return [_chunk("B-0")]

    async def fake_rerank(q, chunks, top_n=5):
        return chunks[:top_n], []

    monkeypatch.setattr("policy_compass.retrieval.retriever.embed_query", slow_embed)
    monkeypatch.setattr("policy_compass.retrieval.retriever.dense_search", fake_dense)
    monkeypatch.setattr("policy_compass.retrieval.retriever.rerank_chunks", fake_rerank)

    started = time.perf_counter()
    chunks, degraded = await Retriever(bm25=SlowBM25(), milvus=object()).retrieve("补贴")

    assert time.perf_counter() - started < 0.25
    assert {c.chunk_id for c in chunks} == {"A-0", "B-0"}
    assert degraded == []
