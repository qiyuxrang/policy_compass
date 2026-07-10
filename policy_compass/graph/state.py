"""LangGraph 状态定义。字段语义见设计文档 5.1。"""

from typing import Literal, TypedDict

from policy_compass.models import Chunk, Citation


class GraphState(TypedDict, total=False):
    # 输入
    query: str
    history: list[dict]
    # 路由
    intent: Literal["qa", "compare", "clarify", "chitchat"]
    city: str | None
    compare_targets: list[str]
    # 检索
    rewritten_query: str | None
    rewrite_count: int
    chunks: list[Chunk]
    grade: Literal["sufficient", "insufficient"] | None
    degraded: list[dict]
    # 生成与校验
    draft_answer: str | None
    citations: list[Citation]
    verify_result: Literal["pass", "fail"] | None
    verify_feedback: str | None  # 校验失败原因，供重生成参考
    regenerated: bool
    # 输出
    final_answer: str | None
    refusal_reason: str | None
