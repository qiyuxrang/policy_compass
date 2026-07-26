"""共享数据模型：文档元数据、切块、引用。"""

from dataclasses import dataclass


@dataclass
class DocMeta:
    city: str
    doc_title: str
    doc_no: str  # 发文字号，主键
    publish_date: str
    effective_date: str
    validity: str  # 有效 / 废止 / 被修改
    supersedes: str = ""  # 本文件替代的旧文件字号（人工录入）
    superseded_by: str = ""  # ingest 自动回写，禁止手工填
    source_url: str = ""
    file: str = ""  # data/raw/ 下相对路径


@dataclass
class Chunk:
    chunk_id: str  # f"{doc_no}-{chunk_index}"
    text: str  # 含 [文件名·字号·条款号] 前缀
    city: str
    doc_no: str
    doc_title: str
    article_no: str
    validity: str
    source_url: str = ""
    chunk_index: int = 0
    score: float = 0.0  # 检索阶段回填


@dataclass
class Citation:
    doc_no: str
    title: str
    article_no: str
    quote: str  # 原文摘录（chunk 去前缀后前 100 字）
    url: str = ""
    index: int | None = None  # 对应答案中的 [n]
