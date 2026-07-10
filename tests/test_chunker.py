from policy_compass.ingest.chunker import make_chunks, split_long, split_policy
from policy_compass.models import DocMeta

DOC = (
    "测试市应届生补贴办法（2025版）\n"
    "第一条 为吸引应届毕业生来测试市就业，制定本办法。\n"
    "第二条 全日制本科应届毕业生一次性发放生活补贴10000元。\n"
    "第三条 本办法自2025年2月1日起施行。"
)


def test_split_by_articles():
    parts = split_policy(DOC)
    assert [a for a, _ in parts] == ["序言", "第一条", "第二条", "第三条"]
    assert "10000元" in parts[2][1]


def test_no_article_structure_falls_back_to_paragraphs():
    text = "关于开展就业见习的通知\n\n一段说明文字。\n\n另一段说明文字。"
    parts = split_policy(text)
    assert all(a.startswith("段落") or a == "序言" for a, _ in parts)
    assert len(parts) >= 1


def test_split_long_by_sentence():
    long_text = "第一句。" * 300  # 1200 字符，超过 800 上限
    pieces = split_long(long_text, max_len=800)
    assert all(len(p) <= 800 for p in pieces)
    assert "".join(pieces) == long_text


def test_prefix_injected():
    meta = DocMeta(
        city="测试市",
        doc_title="补贴办法",
        doc_no="测1号",
        publish_date="2025-01-01",
        effective_date="2025-02-01",
        validity="有效",
    )
    chunks = make_chunks(DOC, meta)
    assert chunks[0].text.startswith("[补贴办法·测1号·")
    assert chunks[0].chunk_id == "测1号-0"
