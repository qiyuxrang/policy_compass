"""bge-reranker 客户端：熔断打开或调用失败时降级——保持输入（RRF）序截断。"""

import httpx

from policy_compass.config import get_settings
from policy_compass.models import Chunk
from policy_compass.retrieval.breaker import CircuitBreaker

_S = get_settings()
CLIENT = httpx.AsyncClient(timeout=5.0, headers={"Authorization": f"Bearer {_S.rerank_api_key}"})
BREAKER = CircuitBreaker()


async def rerank_chunks(
    query: str, chunks: list[Chunk], top_n: int = 5
) -> tuple[list[Chunk], list[dict]]:
    if not chunks:
        return [], []
    if not (_S.rerank_base_url and _S.rerank_api_key and _S.rerank_model):
        return chunks[:top_n], []
    if BREAKER.is_open:
        return chunks[:top_n], [{"component": "rerank", "reason": "circuit_open"}]
    try:
        resp = await CLIENT.post(
            f"{_S.rerank_base_url}/rerank",
            json={
                "model": _S.rerank_model,
                "query": query,
                "documents": [c.text for c in chunks],
                "top_n": top_n,
            },
        )
        resp.raise_for_status()
        BREAKER.record_success()
        results = sorted(
            resp.json()["results"], key=lambda item: float(item["relevance_score"]), reverse=True
        )
        out = []
        for r in results:
            c = chunks[r["index"]]
            c.score = float(r["relevance_score"])
            out.append(c)
        return out, []
    except Exception:
        BREAKER.record_failure()
        return chunks[:top_n], [{"component": "rerank", "reason": "unavailable"}]


async def close_client() -> None:
    await CLIENT.aclose()
