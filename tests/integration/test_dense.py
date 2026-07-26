"""需要本地 Milvus（docker compose up milvus）。用假向量避免真实 Embedding 调用。"""

from dataclasses import replace
from uuid import uuid4

import pytest

import policy_compass.retrieval.dense as dense_module
from policy_compass.ingest.indexer import ensure_collection, get_milvus, upsert_doc
from policy_compass.models import Chunk
from policy_compass.retrieval.dense import _build_expr, dense_search

pytestmark = pytest.mark.integration


def _chunk(cid, validity="有效", city="测试市"):
    return Chunk(
        chunk_id=cid,
        text=f"[T·{cid}·第一条] 内容",
        city=city,
        doc_no=cid.split("-")[0],
        doc_title="T",
        article_no="第一条",
        validity=validity,
    )


async def test_upsert_and_filtered_search(tmp_path, monkeypatch):
    import policy_compass.ingest.indexer as idx

    collection = f"policy_chunks_test_{uuid4().hex}"
    monkeypatch.setattr(idx, "_S", replace(idx._S, collection=collection))
    monkeypatch.setattr(dense_module, "_S", replace(dense_module._S, collection=collection))
    monkeypatch.setattr(idx, "CHUNKS_PATH", tmp_path / "chunks.jsonl")
    client = get_milvus()
    try:
        ensure_collection(client)
        vec_a, vec_b = [1.0] + [0.0] * 1023, [0.0, 1.0] + [0.0] * 1022
        upsert_doc(client, "A", [_chunk("A-0")], [vec_a])
        upsert_doc(client, "B", [_chunk("B-0", validity="废止")], [vec_b])
        got = await dense_search(client, vec_a, city="测试市", top_k=5)
        ids = [c.chunk_id for c in got]
        assert "A-0" in ids and "B-0" not in ids  # 废止被过滤下推排除
    finally:
        if client.has_collection(collection):
            client.drop_collection(collection)


def test_city_filter_rejects_expr_injection():
    expr = _build_expr('测试市" or validity == "废止', include_expired=False)
    assert 'or validity == "废止' not in expr
    assert 'city == "__invalid_city__"' in expr
