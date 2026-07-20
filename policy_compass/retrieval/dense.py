"""Milvus 稠密检索：boolean expr 过滤下推（filtered search）。
pymilvus 同步客户端以 asyncio.to_thread 包装（若所装版本含 AsyncMilvusClient 可替换）。"""

import asyncio
import re

from policy_compass.config import get_settings
from policy_compass.models import Chunk

_S = get_settings()
_FIELDS = [
    "text",
    "city",
    "doc_no",
    "doc_title",
    "article_no",
    "validity",
    "source_url",
    "chunk_index",
]
_SAFE_CITY = re.compile(r"^[\w\u4e00-\u9fff·（）() -]{1,20}$")
_INVALID_CITY_SENTINEL = "__invalid_city__"


def _safe_city(city: str) -> str:
    if _SAFE_CITY.fullmatch(city):
        return city
    return _INVALID_CITY_SENTINEL


def _build_expr(city: str | None, include_expired: bool) -> str:
    conds = []
    if city:
        conds.append(f'city == "{_safe_city(city)}"')
    if not include_expired:
        conds.append('validity == "有效"')
    return " and ".join(conds)


async def dense_search(
    client,
    query_vector: list[float],
    city: str | None = None,
    include_expired: bool = False,
    top_k: int = 20,
) -> list[Chunk]:
    def _run():
        return client.search(
            collection_name=_S.collection,
            data=[query_vector],
            limit=top_k,
            filter=_build_expr(city, include_expired),
            output_fields=_FIELDS,
        )

    res = await asyncio.to_thread(_run)
    out = []
    for hit in res[0]:
        e = dict(hit["entity"])
        out.append(Chunk(chunk_id=hit["id"], score=float(hit["distance"]), **e))
    return out
