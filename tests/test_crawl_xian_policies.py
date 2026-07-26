import csv

from scripts.crawl_xian_policies import (
    candidate_rows,
    read_known_ids,
    read_known_titles,
    write_candidates,
)


def test_candidate_rows_are_safe_deduplicated_and_writable(tmp_path):
    payload = [
        {
            "title": "  高校毕业生补贴\n通知  ",
            "url": "/wsfw/jycy/zcwj/100.html",
            "resourcePublicationDate": "2025-01-02 10:00:00",
            "resourceSummary": " 补贴说明 ",
        },
        {
            "title": "重复",
            "url": "/wsfw/jycy/zcwj/100.html",
            "resourcePublicationDate": "2025-01-02 10:00:00",
        },
        {
            "title": "已入库",
            "url": "/wsfw/jycy/zcwj/201.html",
            "resourcePublicationDate": "2024-01-01 00:00:00",
        },
        {"title": "外站", "url": "https://example.com/policy.html"},
        {"title": "缺少链接", "url": ""},
    ]
    metadata = tmp_path / "metadata.csv"
    with metadata.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source_url", "doc_title"])
        writer.writeheader()
        writer.writerow(
            {
                "source_url": "https://xahrss.xa.gov.cn/xxgk/zcwj/hzgfxwj/200.html",
                "doc_title": "已 入 库",
            }
        )

    rows = candidate_rows(payload, read_known_ids(metadata), read_known_titles(metadata))

    assert rows == [
        {
            "selected": "",
            "validity_status": "待核验",
            "valid_until": "",
            "checked_on": "",
            "review_note": "",
            "city": "西安",
            "doc_title": "高校毕业生补贴 通知",
            "publish_date": "2025-01-02",
            "source_url": "https://xahrss.xa.gov.cn/wsfw/jycy/zcwj/100.html",
            "summary": "补贴说明",
        }
    ]

    output = tmp_path / "candidates.csv"
    write_candidates(rows, output)
    with output.open(encoding="utf-8-sig", newline="") as f:
        assert list(csv.DictReader(f)) == rows


def test_write_candidates_preserves_existing_review(tmp_path):
    output = tmp_path / "candidates.csv"
    original = {
        "selected": "是",
        "validity_status": "有效",
        "valid_until": "2027-12-31",
        "checked_on": "2026-07-26",
        "review_note": "正文明确执行到2027年底",
        "city": "西安",
        "doc_title": "旧标题",
        "publish_date": "2025-06-24",
        "source_url": "https://xahrss.xa.gov.cn/wsfw/jycy/zcwj/100.html",
        "summary": "旧摘要",
    }
    write_candidates([original], output)

    refreshed = dict(original)
    refreshed.update(
        {
            "selected": "",
            "validity_status": "待核验",
            "valid_until": "",
            "checked_on": "",
            "review_note": "",
            "doc_title": "新标题",
            "summary": "新摘要",
        }
    )
    write_candidates([refreshed], output)

    with output.open(encoding="utf-8-sig", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["doc_title"] == "新标题"
    assert row["summary"] == "新摘要"
    assert row["selected"] == "是"
    assert row["validity_status"] == "有效"
    assert row["valid_until"] == "2027-12-31"
    assert row["checked_on"] == "2026-07-26"
    assert row["review_note"] == "正文明确执行到2027年底"
