from policy_compass.models import Chunk, Citation, DocMeta


def test_chunk_defaults():
    c = Chunk(
        chunk_id="d1-0",
        text="[A·测人社发1号·第一条] 正文",
        city="测试市",
        doc_no="测人社发1号",
        doc_title="A",
        article_no="第一条",
        validity="有效",
    )
    assert c.score == 0.0 and c.chunk_index == 0


def test_docmeta_superseded_by_default_empty():
    m = DocMeta(
        city="测试市",
        doc_title="A",
        doc_no="测人社发1号",
        publish_date="2025-01-01",
        effective_date="2025-02-01",
        validity="有效",
    )
    assert m.superseded_by == "" and m.supersedes == ""


def test_citation_index_defaults_to_none():
    citation = Citation(doc_no="A", title="文件A", article_no="第一条", quote="原文")
    assert citation.index is None
