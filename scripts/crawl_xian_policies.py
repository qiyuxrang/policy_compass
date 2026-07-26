"""抓取西安市人社局政策列表第一页，生成待审核候选 CSV。"""

import argparse
import csv
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

BASE_URL = "https://xahrss.xa.gov.cn"
ARTICLE_PATH = "/wsfw/jycy/zcwj/"
PAGE_URL = f"{BASE_URL}{ARTICLE_PATH}pages/1.json"
FIELDS = (
    "selected",
    "validity_status",
    "valid_until",
    "checked_on",
    "review_note",
    "city",
    "doc_title",
    "publish_date",
    "source_url",
    "summary",
)
REVIEW_FIELDS = FIELDS[:5]


def _clean(value: object) -> str:
    return " ".join(str(value or "").split())


def _title_key(value: object) -> str:
    return _clean(value).replace(" ", "")


def _official_url(value: object) -> str | None:
    parsed = urlsplit(urljoin(BASE_URL, _clean(value)))
    if (
        parsed.scheme != "https"
        or parsed.hostname != "xahrss.xa.gov.cn"
        or not parsed.path.startswith(ARTICLE_PATH)
        or not parsed.path.endswith(".html")
    ):
        return None
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _document_id(value: object) -> str | None:
    parsed = urlsplit(urljoin(BASE_URL, _clean(value)))
    if parsed.hostname != "xahrss.xa.gov.cn" or not parsed.path.endswith(".html"):
        return None
    return Path(parsed.path).stem


def candidate_rows(
    payload: object, known_ids: set[str], known_titles: set[str] | None = None
) -> list[dict[str, str]]:
    if not isinstance(payload, list):
        raise ValueError("政策列表响应必须是数组")

    seen = set(known_ids)
    seen_titles = set(known_titles or ())
    rows = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        title = _clean(item.get("title"))
        title_key = _title_key(title)
        url = _official_url(item.get("url"))
        doc_id = _document_id(url)
        if not title or not url or not doc_id or doc_id in seen or title_key in seen_titles:
            continue
        seen.add(doc_id)
        seen_titles.add(title_key)
        rows.append(
            {
                "selected": "",
                "validity_status": "待核验",
                "valid_until": "",
                "checked_on": "",
                "review_note": "",
                "city": "西安",
                "doc_title": title,
                "publish_date": _clean(item.get("resourcePublicationDate")).split(" ", 1)[0],
                "source_url": url,
                "summary": _clean(item.get("resourceSummary")),
            }
        )
    return rows


def read_known_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {
            doc_id for row in csv.DictReader(f) if (doc_id := _document_id(row.get("source_url")))
        }


def read_known_titles(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {
            title_key
            for row in csv.DictReader(f)
            if (title_key := _title_key(row.get("doc_title")))
        }


def write_candidates(rows: list[dict[str, str]], path: Path) -> None:
    reviews: dict[str, dict[str, str]] = {}
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            for existing in csv.DictReader(f):
                if doc_id := _document_id(existing.get("source_url")):
                    reviews[doc_id] = {field: existing.get(field, "") for field in REVIEW_FIELDS}

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            merged = dict(row)
            if review := reviews.get(_document_id(row.get("source_url")) or ""):
                merged.update(review)
            writer.writerow(merged)


def fetch_first_page() -> object:
    headers = {"User-Agent": "PolicyCompass/0.1 (+local research project)"}
    with httpx.Client(headers=headers, timeout=20, follow_redirects=True) as client:
        response = client.get(PAGE_URL)
        response.raise_for_status()
        return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("data/metadata.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/crawl_candidates.csv"))
    args = parser.parse_args()

    payload = fetch_first_page()
    rows = candidate_rows(
        payload,
        read_known_ids(args.metadata),
        read_known_titles(args.metadata),
    )
    write_candidates(rows, args.output)
    print(f"[crawl] {len(rows)} candidates -> {args.output}")


if __name__ == "__main__":
    main()
