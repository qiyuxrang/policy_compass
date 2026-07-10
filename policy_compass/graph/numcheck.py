"""verify 规则层：抽取答案中的金额/百分比并归一化，核对是否见于引用原文。
只盯金额与比例（幻觉高危项），年份/条款号等数字不纳入，避免误伤。"""

import re

_AMOUNT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(万元|万|元|%)")


def extract_amounts(text: str) -> set[tuple[float, str]]:
    out: set[tuple[float, str]] = set()
    for m in _AMOUNT_RE.finditer(text):
        val, unit = float(m.group(1)), m.group(2)
        if unit in ("万元", "万"):
            out.add((val * 10000, "元"))
        else:
            out.add((val, unit))
    return out


def unsupported_amounts(answer: str, quotes: list[str]) -> set[tuple[float, str]]:
    """返回答案中出现、但所有引用原文中都不存在的金额集合。空集 = 通过。"""
    supported: set[tuple[float, str]] = set()
    for q in quotes:
        supported |= extract_amounts(q)
    return {a for a in extract_amounts(answer) if a not in supported}
