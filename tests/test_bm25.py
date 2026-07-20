from policy_compass.models import Chunk
from policy_compass.retrieval.bm25 import BM25Retriever


def _chunk(cid, text, city="测试市", validity="有效"):
    return Chunk(
        chunk_id=cid,
        text=text,
        city=city,
        doc_no=cid.split("-")[0],
        doc_title="T",
        article_no="第一条",
        validity=validity,
    )


CHUNKS = [
    _chunk("A-0", "本科应届毕业生发放生活补贴10000元"),
    _chunk("B-0", "硕士研究生发放生活补贴30000元", validity="废止"),
    _chunk("C-0", "天气晴朗适合出行", city="别市"),
]


def test_search_hits_relevant():
    r = BM25Retriever(CHUNKS)
    got = r.search("应届生生活补贴多少钱", top_k=2)
    assert got and got[0].chunk_id == "A-0"


def test_validity_filter_default_excludes_expired():
    r = BM25Retriever(CHUNKS)
    ids = [c.chunk_id for c in r.search("生活补贴", top_k=5)]
    assert "B-0" not in ids


def test_include_expired_for_compare():
    r = BM25Retriever(CHUNKS)
    ids = [c.chunk_id for c in r.search("生活补贴", include_expired=True, top_k=5)]
    assert "B-0" in ids


def test_city_filter():
    r = BM25Retriever(CHUNKS)
    ids = [c.chunk_id for c in r.search("晴朗", city="测试市", top_k=5)]
    assert "C-0" not in ids


def test_filtered_subset_is_cached():
    r = BM25Retriever(CHUNKS)
    r.search("生活补贴", city="测试市", top_k=5)
    first = r._subset_cache[("测试市", False)][1]
    r.search("一次补贴", city="测试市", top_k=5)
    assert r._subset_cache[("测试市", False)][1] is first
