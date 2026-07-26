import httpx
import pytest

from policy_compass.models import Chunk
from policy_compass.retrieval import embedder
from policy_compass.retrieval import rerank as rr


class FakeResp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._p


@pytest.fixture(autouse=True)
def reset_breakers():
    embedder.BREAKER.record_success()
    rr.BREAKER.record_success()


async def test_embed_batches(monkeypatch):
    calls = []

    async def fake_post(url, **kw):
        calls.append(kw["json"]["input"])
        return FakeResp({"data": [{"embedding": [0.1] * 4} for _ in kw["json"]["input"]]})

    monkeypatch.setattr(embedder.CLIENT, "post", fake_post)
    vecs = await embedder.embed_texts([f"t{i}" for i in range(40)], batch_size=32)
    assert len(vecs) == 40 and len(calls) == 2  # 40 条按 32 分两批


async def test_embed_failure_records_breaker(monkeypatch):
    async def boom(url, **kw):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(embedder.CLIENT, "post", boom)
    for _ in range(3):
        with pytest.raises(httpx.ConnectError):
            await embedder.embed_texts(["x"])
    assert embedder.BREAKER.is_open


async def test_embed_open_breaker_skips_http(monkeypatch):
    calls = 0

    async def fake_post(url, **kw):
        nonlocal calls
        calls += 1
        return FakeResp({"data": [{"embedding": [0.1]}]})

    monkeypatch.setattr(embedder.CLIENT, "post", fake_post)
    for _ in range(3):
        embedder.BREAKER.record_failure()
    with pytest.raises(RuntimeError, match="circuit breaker is open"):
        await embedder.embed_texts(["x"])
    assert calls == 0


async def test_rerank_fallback_keeps_rrf_order_when_open(monkeypatch):
    monkeypatch.setattr(
        rr,
        "_S",
        type(
            "Settings",
            (),
            {
                "rerank_base_url": "https://rerank.test",
                "rerank_api_key": "key",
                "rerank_model": "model",
            },
        )(),
    )
    for _ in range(3):
        rr.BREAKER.record_failure()
    chunks = [
        Chunk(
            chunk_id=f"c{i}",
            text="t",
            city="测试市",
            doc_no="d",
            doc_title="T",
            article_no="第一条",
            validity="有效",
        )
        for i in range(3)
    ]
    got, degraded = await rr.rerank_chunks("q", chunks, top_n=2)
    assert [c.chunk_id for c in got] == ["c0", "c1"]  # 熔断 → 保持输入（RRF）序
    assert degraded == [{"component": "rerank", "reason": "circuit_open"}]


async def test_rerank_sorts_api_results_by_score(monkeypatch):
    monkeypatch.setattr(
        rr,
        "_S",
        type(
            "Settings",
            (),
            {
                "rerank_base_url": "https://rerank.test",
                "rerank_api_key": "key",
                "rerank_model": "model",
            },
        )(),
    )

    async def fake_post(url, **kw):
        return FakeResp(
            {
                "results": [
                    {"index": 0, "relevance_score": 0.2},
                    {"index": 1, "relevance_score": 0.9},
                ]
            }
        )

    monkeypatch.setattr(rr.CLIENT, "post", fake_post)
    chunks = [
        Chunk(
            chunk_id=f"c{i}",
            text="t",
            city="测试市",
            doc_no="d",
            doc_title="T",
            article_no="第一条",
            validity="有效",
        )
        for i in range(2)
    ]

    got, degraded = await rr.rerank_chunks("q", chunks, top_n=2)

    assert [c.chunk_id for c in got] == ["c1", "c0"]
    assert [c.score for c in got] == [0.9, 0.2]
    assert degraded == []
