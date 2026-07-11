"""图节点：全部为纯 async 函数工厂，依赖（retriever/llm）注入，便于测试。"""

from policy_compass.graph import prompts
from policy_compass.graph.numcheck import unsupported_amounts
from policy_compass.graph.state import GraphState
from policy_compass.models import Citation

MAX_REWRITES = 2
FOLLOWUP_TERMS = ("条件", "材料", "入口", "办理", "期限", "多久", "哪里", "在哪", "怎么申请")
TOPIC_TERMS = (
    "社保",
    "社会保险",
    "创业",
    "见习",
    "实习",
    "就业",
    "落户",
    "生活补贴",
    "补贴",
    "人才",
    "毕业生",
)


def _is_rate_limited(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "free-models-per-day" in msg


def _append_degraded(state: GraphState, component: str, reason: str) -> list[dict]:
    return [*(state.get("degraded") or []), {"component": component, "reason": reason}]


def _context(chunks) -> str:
    return "\n\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(chunks))


def _quote(c) -> str:
    """去掉上下文前缀后取原文前 100 字作为引用摘录。"""
    body = c.text.split("] ", 1)[-1]
    lines = []
    for line in body.splitlines():
        line = line.strip()
        if not line or line == c.doc_title or line.startswith(
            ("发文字号：", "发布机构：", "发布时间：", "成文日期：", "有效性：", "来源：")
        ):
            continue
        lines.append(line)
    body = "\n".join(lines) or body
    return body[:100]


def _citations_from(answer: str, chunks) -> list[Citation]:
    """按答案中出现的 [n] 标记装配结构化引用。"""
    cited = []
    for i, c in enumerate(chunks):
        if f"[{i + 1}]" in answer:
            cited.append(
                Citation(
                    doc_no=c.doc_no,
                    title=c.doc_title,
                    article_no=c.article_no,
                    quote=_quote(c),
                    url=c.source_url,
                )
            )
    return cited


def _fallback_answer(chunks) -> str:
    if not chunks:
        return prompts.REFUSAL_INSUFFICIENT
    lines = []
    for i, c in enumerate(chunks[:3], start=1):
        lines.append(f"{i}. 《{c.doc_title}》{c.article_no}：{_quote(c)} [{i}]")
    return (
        "结论：当前大模型额度受限，先展示知识库中检索到的相关政策依据。\n\n"
        f"依据：\n{chr(10).join(lines)}\n\n"
        "提示：这是无大模型兜底回答，仅做原文摘录；额度恢复后可生成综合回答。"
    )


def _history_text(state: GraphState) -> str:
    lines = []
    for item in (state.get("history") or [])[-3:]:
        query = (item.get("query") or "").strip()
        answer = (item.get("answer") or "").strip()
        if query:
            lines.append(f"上一问：{query}")
        if answer:
            lines.append(f"上一答：{answer[:160]}")
    return "\n".join(lines)


def _effective_query(state: GraphState) -> str:
    history = state.get("history") or []
    if not history or not _is_followup_query(state["query"]):
        return state["query"]
    last_query = (history[-1].get("query") or "").strip()
    return f"{last_query}\n追问：{state['query']}" if last_query else state["query"]


def _is_followup_query(query: str) -> bool:
    q = query.strip()
    if any(city in q for city in prompts.CITIES):
        return False
    if any(term in q for term in TOPIC_TERMS):
        return False
    return len(q) <= 12 or any(term in q for term in FOLLOWUP_TERMS)


def _is_ack(query: str) -> bool:
    return query.strip() in {"好", "好的", "行", "可以", "谢谢", "了解", "明白"}


def make_nodes(retriever, llm):
    async def route(state: GraphState):
        preset_city = state.get("city") if state.get("city") in prompts.CITIES else None
        if state.get("history") and _is_ack(state["query"]):
            text = _history_text(state)
            city = preset_city or next((c for c in prompts.CITIES if c in text), None)
            return {
                "intent": "chitchat",
                "city": city,
                "compare_targets": [],
                "rewrite_count": 0,
            }
        try:
            data = await llm.ainvoke_json(
                prompts.ROUTE_PROMPT.format(
                    cities="、".join(prompts.CITIES),
                    query=state["query"],
                    history=_history_text(state) or "无",
                )
            )
        except Exception as exc:
            if not _is_rate_limited(exc):
                raise
            text = state["query"] + "\n" + _history_text(state)
            city = preset_city or next((c for c in prompts.CITIES if c in text), None)
            return {
                "intent": "qa",
                "city": city,
                "compare_targets": [],
                "rewrite_count": 0,
                "degraded": [{"component": "llm", "reason": "rate_limited"}],
            }
        if not data:  # 解析失败走保守路径：全库 qa，不反问
            return {"intent": "qa", "city": preset_city, "compare_targets": [], "rewrite_count": 0}
        extracted = data.get("city")
        text = state["query"] + "\n" + _history_text(state)
        city = preset_city or (extracted if extracted in prompts.CITIES else None)
        city = city or next((c for c in prompts.CITIES if c in text), None)
        intent = data.get("intent", "qa")
        if intent == "clarify" and city:
            intent = "qa"  # 前端已直传城市则无需反问
        return {
            "intent": intent,
            "city": city,
            "compare_targets": data.get("compare_targets", []) or [],
            "rewrite_count": 0,
        }

    async def clarify(state: GraphState):
        return {"final_answer": prompts.CLARIFY_CITY, "refusal_reason": "需要城市信息"}

    async def chitchat(state: GraphState):
        if state.get("history") and _is_ack(state["query"]):
            return {"final_answer": "好的。你可以继续追问申请条件、办理入口、材料或期限。"}
        return {"final_answer": prompts.REFUSAL_CHITCHAT, "refusal_reason": "闲聊"}

    async def retrieve(state: GraphState):
        query = state.get("rewritten_query") or _effective_query(state)
        chunks, degraded = await retriever.retrieve(
            query, city=state.get("city"), include_expired=state["intent"] == "compare"
        )  # 对比需要旧版
        return {"chunks": chunks, "degraded": degraded}

    async def grade(state: GraphState):
        if not state["chunks"]:
            return {"grade": "insufficient"}
        try:
            data = await llm.ainvoke_json(
                prompts.GRADE_PROMPT.format(
                    query=_effective_query(state), chunks=_context(state["chunks"])
                )
            )
        except Exception as exc:
            if not _is_rate_limited(exc):
                raise
            return {
                "grade": "sufficient",
                "degraded": _append_degraded(state, "llm", "rate_limited"),
            }
        g = (data or {}).get("grade", "sufficient")  # 评估失败视为充分，宁可作答被 verify 拦
        return {"grade": g if g in ("sufficient", "insufficient") else "sufficient"}

    async def rewrite(state: GraphState):
        try:
            data = await llm.ainvoke_json(
                prompts.REWRITE_PROMPT.format(
                    query=state.get("rewritten_query") or _effective_query(state),
                    reason="检索片段与问题相关性不足",
                )
            )
        except Exception as exc:
            if not _is_rate_limited(exc):
                raise
            data = None
        new_q = (data or {}).get("query") or state["query"]
        return {"rewritten_query": new_q, "rewrite_count": state["rewrite_count"] + 1}

    async def refuse(state: GraphState):
        return {"final_answer": prompts.REFUSAL_INSUFFICIENT, "refusal_reason": "依据不足"}

    async def generate(state: GraphState):
        if state["intent"] == "compare":
            prompt = prompts.COMPARE_PROMPT.format(
                query=_effective_query(state),
                context=_context(state["chunks"]),
                targets="、".join(state.get("compare_targets", [])) or "新旧版本",
            )
        else:
            prompt = prompts.GENERATE_PROMPT.format(
                query=_effective_query(state), context=_context(state["chunks"])
            )
        if state.get("verify_feedback"):
            prompt += (
                f"\n\n注意：上一稿未通过审校，原因：{state['verify_feedback']}。请修正后重新作答。"
            )
        try:
            answer = await llm.ainvoke_text(prompt, tags=["answer"])
            degraded = state.get("degraded") or []
        except Exception as exc:
            if not _is_rate_limited(exc):
                raise
            answer = _fallback_answer(state["chunks"])
            degraded = _append_degraded(state, "llm", "rate_limited")
        return {
            "draft_answer": answer,
            "citations": _citations_from(answer, state["chunks"]),
            "degraded": degraded,
        }

    async def verify(state: GraphState):
        answer, chunks = state["draft_answer"], state["chunks"]
        cited_idx = [i for i in range(len(chunks)) if f"[{i + 1}]" in answer]
        quotes = [chunks[i].text for i in cited_idx]
        # 规则层 1：qa 路径引用的文件必须现行有效
        if state["intent"] == "qa" and any(chunks[i].validity != "有效" for i in cited_idx):
            return {"verify_result": "fail", "verify_feedback": "引用了非现行有效的文件"}
        # 规则层 2：金额必须见于引用原文
        bad = unsupported_amounts(answer, quotes)
        if bad:
            return {
                "verify_result": "fail",
                "verify_feedback": f"以下金额未见于引用原文: {sorted(bad)}",
            }
        # LLM 层：逐句支持性审校
        try:
            data = await llm.ainvoke_json(
                prompts.VERIFY_PROMPT.format(answer=answer, context=_context(chunks))
            )
        except Exception as exc:
            if not _is_rate_limited(exc):
                raise
            return {
                "verify_result": "pass",
                "final_answer": answer,
                "degraded": _append_degraded(state, "llm_verify", "rate_limited"),
            }
        unsupported = (data or {}).get("unsupported", [])
        if unsupported:
            return {
                "verify_result": "fail",
                "verify_feedback": f"以下表述缺乏资料支持: {unsupported[:3]}",
            }
        return {"verify_result": "pass", "final_answer": answer}

    async def mark_regenerated(state: GraphState):
        return {"regenerated": True}

    async def degrade(state: GraphState):
        """两次校验都失败：只输出引用原文摘录，不输出模型自由表述。"""
        lines = [f"《{c.title}》{c.article_no}：{c.quote}" for c in state.get("citations", [])]
        body = "\n".join(lines) if lines else "（无可引用的原文）"
        return {
            "final_answer": f"以下为相关文件原文摘录（系统未能生成可靠的综合回答）：\n{body}",
            "refusal_reason": "校验未通过，降级为原文摘录",
        }

    return {
        "route": route,
        "clarify": clarify,
        "chitchat": chitchat,
        "retrieve": retrieve,
        "grade": grade,
        "rewrite": rewrite,
        "refuse": refuse,
        "generate": generate,
        "verify": verify,
        "mark_regenerated": mark_regenerated,
        "degrade": degrade,
    }
