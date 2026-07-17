"""bge-m3 Embedding 客户端：模块级单例 AsyncClient（连接池复用）、
批量请求、超时 5s、重试 1 次、熔断接入。"""

import asyncio

import httpx

from policy_compass.config import get_settings
from policy_compass.retrieval.breaker import CircuitBreaker

_S = get_settings()
CLIENT = httpx.AsyncClient(timeout=5.0, headers={"Authorization": f"Bearer {_S.embed_api_key}"})
BREAKER = CircuitBreaker()


async def embed_texts(texts: list[str], batch_size: int = 10) -> list[list[float]]:
    """批量向量化。失败向上抛异常，由调用方决定降级；熔断计数在此维护。"""
    vecs: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        if BREAKER.is_open:
            raise RuntimeError("embedding circuit breaker is open")
        batch = texts[i : i + batch_size]
        for attempt in (1, 2):  # 重试 1 次
            try:
                resp = await CLIENT.post(
                    f"{_S.embed_base_url}/embeddings",
                    json={"model": _S.embed_model, "input": batch},
                )
                resp.raise_for_status()
                vecs.extend(d["embedding"] for d in resp.json()["data"])
                BREAKER.record_success()
                break
            except Exception:
                if attempt == 2:
                    BREAKER.record_failure()
                    raise
                await asyncio.sleep(0.5)
    return vecs


async def embed_query(text: str) -> list[float]:
    return (await embed_texts([text]))[0]


async def close_client() -> None:
    await CLIENT.aclose()
