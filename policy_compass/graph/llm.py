"""LLM 封装：JSON 输出解析（剥代码块围栏）+ 失败重试 1 次。
真实模型经 langchain_openai.ChatOpenAI；测试注入 FakeLLM。"""

import asyncio
import json
import re

import httpx
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from policy_compass.config import get_settings

# LLM 走 DeepSeek 实例化的 httpx 客户端，显式 trust_env=False：忽略本机
# HTTP_PROXY/HTTPS_PROXY，直连 DeepSeek。代理转发会偶发 404，且境内外均无需代理。
_NO_PROXY_ASYNC = httpx.AsyncClient(trust_env=False, timeout=30)
_NO_PROXY_SYNC = httpx.Client(trust_env=False, timeout=30)


def make_chat_model() -> ChatOpenAI:
    s = get_settings()
    return ChatOpenAI(
        model=s.llm_model,
        base_url=s.llm_base_url,
        api_key=s.llm_api_key,
        temperature=0.1,
        timeout=30,
        http_async_client=_NO_PROXY_ASYNC,
        http_client=_NO_PROXY_SYNC,
    )


def parse_json_block(text: str):
    """剥掉 markdown 围栏后解析 JSON；失败返回 None（调用方走保守路径）。"""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    raw = (m.group(1) if m else text).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _is_transient(exc: Exception) -> bool:
    """DeepSeek v4 后端偶发 404、网络抖动等瞬时错误，重试即可消化；401 等不重试。"""
    # openai.APIConnectionError / APITimeoutError 等连接级错误
    from openai import APIConnectionError, APIStatusError

    if isinstance(exc, APIConnectionError):
        return True
    if isinstance(exc, APIStatusError):
        # 404 偶发、5xx 服务端错误重试；4xx 鉴权/请求格式错误不重试
        return exc.status_code == 404 or exc.status_code >= 500
    # 流式读取中途断连：openai SDK 只在请求阶段包装传输错误，astream 迭代
    # 阶段的 httpx.ReadError/RemoteProtocolError 会裸抛出来
    return isinstance(exc, httpx.TransportError)


class LLM:
    """图节点使用的统一接口；测试用同接口的 FakeLLM 替换。"""

    # DeepSeek v4 后端对短时连发请求偶发 404，退避需跨过其限速窗口（~2s）。
    _max_retries = 3  # 瞬时错误最多重试次数（首次 + 重试 = _max_retries + 1 次调用）
    _backoff = 2.0  # 重试退避秒数，跨过 DeepSeek 限速窗口

    def __init__(self, chat_model=None):
        self.chat = chat_model or make_chat_model()
        # 取证计数器：瞬时错误重试与 JSON 解析重试分开统计，评测按用例采样差值
        self.stats = {"transient_retries": 0, "parse_retries": 0}

    async def _call_with_retry(self, coro_fn):
        """对 LLM 调用包一层瞬时错误重试。404/连接错误退避重试，其他直接抛。"""
        last_exc = None
        for attempt in range(self._max_retries + 1):
            try:
                return await coro_fn()
            except Exception as exc:
                last_exc = exc
                if not _is_transient(exc) or attempt == self._max_retries:
                    raise
                self.stats["transient_retries"] += 1
                await asyncio.sleep(self._backoff)
        raise last_exc  # 不可达，保持类型检查满意

    async def ainvoke_json(self, prompt: str) -> dict | None:
        for attempt in range(2):  # 解析失败重试 1 次
            resp = await self._call_with_retry(
                lambda: self.chat.ainvoke([HumanMessage(content=prompt)])
            )
            data = parse_json_block(resp.content)
            if isinstance(data, dict):
                return data
            if attempt == 0:
                self.stats["parse_retries"] += 1
        return None

    async def ainvoke_text(self, prompt: str, tags: list[str] | None = None) -> str:
        # 模型 chunk 先在服务端收齐；图校验通过后再向客户端发送完整答案。
        chunks: list[str] = []

        async def stream_once():
            chunks.clear()
            async for chunk in self.chat.astream(
                [HumanMessage(content=prompt)], config={"tags": tags or []}
            ):
                if chunk.content:
                    chunks.append(chunk.content)

        await self._call_with_retry(stream_once)
        return "".join(chunks)
