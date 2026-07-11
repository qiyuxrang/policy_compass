"""FastAPI 服务：SSE 流式问答 + 语料清单 + 健康检查。
SSE 事件协议见设计文档 6.2；LangGraph astream_events 到协议的映射在 event_to_sse。"""

import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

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


class ChatRequest(BaseModel):
    query: str
    city: str | None = None  # 前端城市选择器直传，优先于路由抽取
    history: list[dict] = []


def event_to_sse(ev: dict) -> dict | None:
    """astream_events(v2) → SSE 协议事件；不认识的事件返回 None。"""
    kind, name, tags = ev.get("event"), ev.get("name"), ev.get("tags", [])
    if kind == "on_chain_start" and name in NODE_NAMES:
        return {"type": "node", "node": name, "status": "start", "detail": {}}
    if kind == "on_chain_end" and name in NODE_NAMES:
        return {"type": "node", "node": name, "status": "end", "detail": {}}
    if kind == "on_chat_model_stream" and "answer" in tags:
        content = ev["data"]["chunk"].content
        return {"type": "token", "content": content} if content else None
    return None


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
    return str(exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    from policy_compass.graph.build import build_graph
    from policy_compass.graph.llm import LLM
    from policy_compass.ingest.indexer import get_milvus, load_chunks
    from policy_compass.retrieval.bm25 import BM25Retriever
    from policy_compass.retrieval.retriever import Retriever

    chunks = load_chunks()
    bm25 = BM25Retriever(chunks, userdict=Path("data/userdict.txt"))
    retriever = Retriever(bm25=bm25, milvus=get_milvus())
    GRAPH["graph"] = build_graph(retriever, LLM())
    yield
    GRAPH.clear()


app = FastAPI(title="政策罗盘", lifespan=lifespan)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    async def stream():
        state = {"query": req.query, "history": req.history[-4:]}
        if req.city:
            state["city"] = req.city
        # 累积各节点 on_chain_end 的 partial state，图跑完即为最终状态的浅合并
        final: dict = {}
        try:
            async for ev in GRAPH["graph"].astream_events(state, version="v2"):
                sse = event_to_sse(ev)
                if sse:
                    yield f"data: {json.dumps(sse, ensure_ascii=False)}\n\n"
                if (
                    ev.get("event") == "on_chain_end"
                    and ev.get("name") in NODE_NAMES
                    and isinstance(ev.get("data", {}).get("output"), dict)
                ):
                    output = ev["data"]["output"]
                    if ev.get("name") == "retrieve":
                        retrieved = retrieved_to_sse(output)
                        if retrieved:
                            yield f"data: {json.dumps(retrieved, ensure_ascii=False)}\n\n"
                    final.update(output)
            for d in final.get("degraded") or []:
                yield f"data: {json.dumps({'type': 'degraded', **d}, ensure_ascii=False)}\n\n"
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
                        "type": "final",
                        "content": final.get("final_answer", ""),
                        "refusal": bool(final.get("refusal_reason")),
                    },
                    ensure_ascii=False,
                )
                + "\n\n"
            )
        except Exception as e:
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
