"""条款感知切块：按“第X条”边界切分；无条款结构退化为段落合并；
超长条款按句边界二分。每块注入 [文件名·字号·条款号] 上下文前缀。"""

import re

from policy_compass.models import Chunk, DocMeta

ARTICLE_RE = re.compile(r"第[一二三四五六七八九十百零\d]+条")
MAX_LEN = 800  # 超过则按句二分
PARA_TARGET = 500  # 段落退化路径的合并目标长度


def split_long(text: str, max_len: int = MAX_LEN) -> list[str]:
    """按句号/分号边界二分，直到每段不超过 max_len。保证拼接无损。"""
    if len(text) <= max_len:
        return [text]
    sentences = [s for s in re.split(r"(?<=[。；])", text) if s]
    mid, acc = len(text) // 2, 0
    for i, s in enumerate(sentences):
        acc += len(s)
        if acc >= mid and i < len(sentences) - 1:
            left, right = "".join(sentences[: i + 1]), "".join(sentences[i + 1 :])
            return split_long(left, max_len) + split_long(right, max_len)
    return [text]  # 单句超长，不再切（政策文本中极罕见）


def split_policy(text: str) -> list[tuple[str, str]]:
    """返回 [(条款号, 文本)]。有“第X条”结构按条款切；否则按空行段落合并。"""
    matches = list(ARTICLE_RE.finditer(text))
    if matches:
        parts: list[tuple[str, str]] = []
        if matches[0].start() > 0:
            head = text[: matches[0].start()].strip()
            if head:
                parts.append(("序言", head))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            parts.append((m.group(), text[m.start() : end].strip()))
        return parts
    # 退化路径：按空行分段后向 PARA_TARGET 合并
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    merged, buf = [], ""
    for p in paras:
        if buf and len(buf) + len(p) > PARA_TARGET:
            merged.append(buf)
            buf = p
        else:
            buf = f"{buf}\n{p}" if buf else p
    if buf:
        merged.append(buf)
    return [(f"段落{i + 1}", m) for i, m in enumerate(merged)]


def make_chunks(text: str, meta: DocMeta) -> list[Chunk]:
    """切块并装配 Chunk：注入上下文前缀、继承文档元数据。"""
    chunks: list[Chunk] = []
    for article_no, body in split_policy(text):
        for piece in split_long(body):
            idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{meta.doc_no}-{idx}",
                    text=f"[{meta.doc_title}·{meta.doc_no}·{article_no}] {piece}",
                    city=meta.city,
                    doc_no=meta.doc_no,
                    doc_title=meta.doc_title,
                    article_no=article_no,
                    validity=meta.validity,
                    source_url=meta.source_url,
                    chunk_index=idx,
                )
            )
    return chunks
