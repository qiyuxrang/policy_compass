"""LLM 封装：JSON 输出解析（剥代码块围栏）+ 失败重试 1 次。
真实模型经 langchain_openai.ChatOpenAI；测试注入 FakeLLM。"""

import json
import re

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from policy_compass.config import get_settings


def make_chat_model() -> ChatOpenAI:
    s = get_settings()
    return ChatOpenAI(
        model=s.llm_model,
        base_url=s.llm_base_url,
        api_key=s.llm_api_key,
        temperature=0.1,
        timeout=30,
    )


def parse_json_block(text: str):
    """剥掉 markdown 围栏后解析 JSON；失败返回 None（调用方走保守路径）。"""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    raw = (m.group(1) if m else text).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


class LLM:
    """图节点使用的统一接口；测试用同接口的 FakeLLM 替换。"""

    def __init__(self, chat_model=None):
        self.chat = chat_model or make_chat_model()

    async def ainvoke_json(self, prompt: str) -> dict | None:
        for _ in range(2):  # 解析失败重试 1 次
            resp = await self.chat.ainvoke([HumanMessage(content=prompt)])
            data = parse_json_block(resp.content)
            if isinstance(data, dict):
                return data
        return None

    async def ainvoke_text(self, prompt: str, tags: list[str] | None = None) -> str:
        # tags=["answer"] 的调用会通过 LangGraph astream_events 逐 token 透传到 SSE。
        chunks: list[str] = []
        async for chunk in self.chat.astream(
            [HumanMessage(content=prompt)], config={"tags": tags or []}
        ):
            if chunk.content:
                chunks.append(chunk.content)
        return "".join(chunks)
