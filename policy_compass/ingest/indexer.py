"""索引写入：chunks.jsonl（BM25 语料，单一事实来源）+ Milvus（稠密向量）。
增量按 doc_no 先删后插。"""

import json
from dataclasses import asdict
from pathlib import Path

from pymilvus import DataType, MilvusClient

from policy_compass.config import get_settings
from policy_compass.models import Chunk

_S = get_settings()
CHUNKS_PATH = Path("data/chunks.jsonl")


def get_milvus() -> MilvusClient:
    return MilvusClient(uri=_S.milvus_uri)


def ensure_collection(client: MilvusClient) -> None:
    """建集合：标量字段全部冗余入索引，检索零 join。"""
    if client.has_collection(_S.collection):
        return
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=_S.embed_dim)
    schema.add_field("text", DataType.VARCHAR, max_length=4096)
    for f in ("city", "doc_no", "doc_title", "article_no", "validity", "source_url"):
        schema.add_field(f, DataType.VARCHAR, max_length=512)
    schema.add_field("chunk_index", DataType.INT64)
    index = client.prepare_index_params()
    index.add_index("vector", index_type="AUTOINDEX", metric_type="COSINE")
    client.create_collection(_S.collection, schema=schema, index_params=index)


def upsert_doc(
    client: MilvusClient, doc_no: str, chunks: list[Chunk], vectors: list[list[float]]
) -> int:
    """按 doc_no 先删后插；同步维护 chunks.jsonl。"""
    rows = []
    for c, v in zip(chunks, vectors, strict=True):
        d = asdict(c)
        d.pop("score")
        d["vector"] = v
        rows.append(d)
    ensure_collection(client)
    client.delete(_S.collection, filter=f'doc_no == "{doc_no}"')
    client.insert(_S.collection, rows)
    _rewrite_jsonl(doc_no, chunks)
    return len(rows)


def _rewrite_jsonl(doc_no: str, chunks: list[Chunk]) -> None:
    old: list[dict] = []
    if CHUNKS_PATH.exists():
        with open(CHUNKS_PATH, encoding="utf-8") as f:
            old = [json.loads(line) for line in f if line.strip()]
    kept = [r for r in old if r["doc_no"] != doc_no]
    kept.extend(asdict(c) for c in chunks)
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_chunks() -> list[Chunk]:
    """BM25 检索层从 chunks.jsonl 加载全量语料。"""
    if not CHUNKS_PATH.exists():
        return []
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
