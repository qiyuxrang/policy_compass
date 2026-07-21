"""FastAPI 服务：SSE 流式问答 + 语料清单 + 健康检查。
SSE 事件协议见设计文档 6.2；LangGraph astream_events 到协议的映射在 event_to_sse。"""

import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

NODE_NAMES = {
    "route",
    "clarify",
    "chitchat",
    "retrieve",
    "grade",
    "rewrite",
    "refuse",
    "generate",
    "verify",
    "degrade",
}
GRAPH = {}  # lifespan 填充：{"graph": ...}


class HistoryItem(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(default="", max_length=500)
    answer: str = Field(default="", max_length=10_000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=500)
    city: str | None = Field(default=None, max_length=20)  # 前端城市选择器直传
    history: list[HistoryItem] = Field(default_factory=list, max_length=20)


def event_to_sse(ev: dict) -> dict | None:
    """astream_events(v2) → SSE 进度事件；生成草稿在校验前不得透传。"""
    kind, name = ev.get("event"), ev.get("name")
    if kind == "on_chain_start" and name in NODE_NAMES:
        return {"type": "node", "node": name, "status": "start", "detail": {}}
    if kind == "on_chain_end" and name in NODE_NAMES:
        return {"type": "node", "node": name, "status": "end", "detail": {}}
    return None


def verified_answer_events(answer: str, chunk_size: int = 24):
    """把已经通过图校验的最终答案切成 SSE token 事件。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    for start in range(0, len(answer), chunk_size):
        yield {"type": "token", "content": answer[start : start + chunk_size]}


def retrieved_to_sse(output: dict) -> dict | None:
    chunks = output.get("chunks") or []
    if not chunks:
        return None

    docs: dict[str, dict] = {}
    for chunk in chunks:
        doc_no = getattr(chunk, "doc_no", "")
        title = getattr(chunk, "doc_title", "")
        key = doc_no or title
        if not key:
            continue

        item = docs.setdefault(
            key,
            {
                "doc_no": doc_no,
                "title": title,
                "url": getattr(chunk, "source_url", ""),
                "articles": [],
                "score": float(getattr(chunk, "score", 0.0) or 0.0),
            },
        )
        article_no = getattr(chunk, "article_no", "")
        if article_no and article_no not in item["articles"]:
            item["articles"].append(article_no)
        item["score"] = max(item["score"], float(getattr(chunk, "score", 0.0) or 0.0))

    items = list(docs.values())[:6]
    return {"type": "retrieved", "items": items} if items else None


def client_error_message(exc: Exception) -> str:
    msg = str(exc).lower()
    if "429" in msg or "rate limit" in msg or "free-models-per-day" in msg:
        return (
            "免费模型额度已用完或正在限流。系统会尽量使用知识库原文兜底；"
            "也可以稍后再试或更换 API key。"
        )
    return "服务暂时不可用，请稍后重试。"


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    from policy_compass.config import ensure_direct_llm

    ensure_direct_llm()
    from policy_compass.graph.build import build_graph
    from policy_compass.graph.llm import LLM
    from policy_compass.ingest.indexer import get_milvus, load_chunks
    from policy_compass.retrieval import embedder, rerank
    from policy_compass.retrieval.bm25 import BM25Retriever
    from policy_compass.retrieval.retriever import Retriever

    chunks = load_chunks()
    bm25 = BM25Retriever(chunks, userdict=Path("data/userdict.txt"))
    retriever = Retriever(bm25=bm25, milvus=get_milvus())
    GRAPH["graph"] = build_graph(retriever, LLM())
    try:
        yield
    finally:
        GRAPH.clear()
        await embedder.close_client()
        await rerank.close_client()


app = FastAPI(title="政策罗盘", lifespan=lifespan)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    async def stream():
        trace_id = uuid4().hex[:12]
        request_started = time.perf_counter()
        node_started: dict[str, float] = {}
        trace_nodes: list[dict] = []
        state = {
            "query": req.query,
            "history": [item.model_dump() for item in req.history[-4:]],
        }
        if req.city:
            state["city"] = req.city
        # 累积各节点 on_chain_end 的 partial state，图跑完即为最终状态的浅合并
        final: dict = {}
        try:
            async for ev in GRAPH["graph"].astream_events(state, version="v2"):
                kind = ev.get("event")
                name = ev.get("name")
                if kind == "on_chain_start" and name in NODE_NAMES:
                    node_started[name] = time.perf_counter()
                sse = event_to_sse(ev)
                if sse:
                    yield f"data: {json.dumps(sse, ensure_ascii=False)}\n\n"
                if (
                    kind == "on_chain_end"
                    and name in NODE_NAMES
                    and isinstance(ev.get("data", {}).get("output"), dict)
                ):
                    output = ev["data"]["output"]
                    if name in node_started:
                        elapsed_ms = round((time.perf_counter() - node_started[name]) * 1000)
                        trace_node = {"node": name, "duration_ms": elapsed_ms}
                        trace_nodes.append(trace_node)
                        yield (
                            "data: "
                            + json.dumps(
                                {"type": "trace_node", "trace_id": trace_id, **trace_node},
                                ensure_ascii=False,
                            )
                            + "\n\n"
                        )
                    if name == "retrieve":
                        retrieved = retrieved_to_sse(output)
                        if retrieved:
                            yield f"data: {json.dumps(retrieved, ensure_ascii=False)}\n\n"
                    final.update(output)
            for d in final.get("degraded") or []:
                yield f"data: {json.dumps({'type': 'degraded', **d}, ensure_ascii=False)}\n\n"
            answer = final.get("final_answer", "")
            for token_event in verified_answer_events(answer):
                yield f"data: {json.dumps(token_event, ensure_ascii=False)}\n\n"
            cits = [asdict(c) for c in final.get("citations") or []]
            if cits:
                yield (
                    "data: "
                    + json.dumps({"type": "citations", "items": cits}, ensure_ascii=False)
                    + "\n\n"
                )
            yield (
                "data: "
                + json.dumps(
                    {
                        "type": "trace",
                        "trace_id": trace_id,
                        "duration_ms": round((time.perf_counter() - request_started) * 1000),
                        "nodes": trace_nodes,
                        "degraded_count": len(final.get("degraded") or []),
                    },
                    ensure_ascii=False,
                )
                + "\n\n"
            )
            yield (
                "data: "
                + json.dumps(
                    {
                        "type": "final",
                        "content": answer,
                        "refusal": bool(final.get("refusal_reason")),
                    },
                    ensure_ascii=False,
                )
                + "\n\n"
            )
        except Exception as e:
            logger.exception("chat stream failed")
            err = json.dumps(
                {"type": "error", "message": client_error_message(e)}, ensure_ascii=False
            )
            yield f"data: {err}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/corpus")
async def corpus():
    from policy_compass.ingest.metadata import load_metadata

    rows = load_metadata(Path("data/metadata.csv"))
    return {"docs": [asdict(r) for r in rows]}


@app.get("/healthz")
async def healthz():
    return {"ok": True}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
