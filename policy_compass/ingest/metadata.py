"""metadata.csv 的加载、校验与版本关联回写。

单向录入规则：新文件行只填 supersedes；旧行的 validity=废止 与
superseded_by 由 apply_supersedes 自动回写，杜绝手工改两处的不一致。
"""

import csv
from dataclasses import asdict, replace
from pathlib import Path

from policy_compass.models import DocMeta

VALID_VALIDITY = {"有效", "废止", "被修改"}


class MetadataError(ValueError):
    pass


def load_metadata(path: Path) -> list[DocMeta]:
    with open(path, encoding="utf-8") as f:
        rows = [DocMeta(**r) for r in csv.DictReader(f)]
    seen = set()
    for r in rows:
        if r.doc_no in seen:
            raise MetadataError(f"发文字号重复: {r.doc_no}")
        seen.add(r.doc_no)
        if r.validity not in VALID_VALIDITY:
            raise MetadataError(f"validity 非法: {r.doc_no} -> {r.validity}")
    return rows


def apply_supersedes(rows: list[DocMeta]) -> list[DocMeta]:
    """按 supersedes 列回写旧行；返回新列表，不修改输入。"""
    by_no = {r.doc_no: r for r in rows}
    for r in rows:
        if r.supersedes and r.supersedes not in by_no:
            raise MetadataError(f"supersedes 指向不存在的字号: {r.supersedes}")
    out = {r.doc_no: r for r in rows}
    for r in rows:
        if r.supersedes:
            old = out[r.supersedes]
            out[r.supersedes] = replace(old, validity="废止", superseded_by=r.doc_no)
    return list(out.values())


def save_metadata(rows: list[DocMeta], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        w.writeheader()
        w.writerows(asdict(r) for r in rows)
