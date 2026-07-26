"""SSE 流式接口的系统测试。

策略：main.py 的 chat 端点从模块级 `GRAPH["graph"]` 取图并调用
`astream_events(state, version="v2")`。这里注入一个 FakeGraph，按脚本化事件
序列驱动端点，验证对外 SSE 协议的完整组装——`node`→`retrieved`→`trace_node`
→`token`→`citations`→`degraded`→`trace`→`final`，以及异常分支兜底。

不触发 lifespan（不用 `with TestClient` 上下文），从而避免真实的 Milvus / Embedding
依赖；`GRAPH` 直接 monkeypatch。"""

import json

import pytest
from starlette.testclient import TestClient

from policy_compass.app import main as app_module
from policy_compass.app.main import app
from policy_compass.models import Chunk

ROUTE_START = {"event": "on_chain_start", "name": "route", "tags": [], "data": {}}
ROUTE_END = {
    "event": "on_chain_end",
    "name": "route",
    "tags": [],
    "data": {"output": {"intent": "qa"}},
}
RETRIEVE_START = {"event": "on_chain_start", "name": "retrieve", "tags": [], "data": {}}
RETRIEVE_END = {
    "event": "on_chain_end",
    "name": "retrieve",
    "tags": [],
    "data": {"output": {"chunks": []}},
}
GENERATE_END = {
    "event": "on_chain_end",
    "name": "generate",
    "tags": [],
    "data": {
        "output": {
            "final_answer": "本科补贴10000元 [1]",
            "citations": [
                Chunk(
                    chunk_id="A-0",
                    text="[文件A·A号·第二条] 本科应届生发放生活补贴10000元",
                    city="测试市",
                    doc_no="A",
                    doc_title="文件A",
                    article_no="第二条",
                    validity="有效",
                    source_url="https://example.gov/a",
                    score=0.9,
                )
            ],
            "degraded": [],
            "refusal_reason": None,
        }
    },
}
GENERATE_END_DEGRADED = {
    "event": "on_chain_end",
    "name": "generate",
    "tags": [],
    "data": {
        "output": {
            "final_answer": "原文摘录：本科补贴10000元",
            "citations": [],
            "degraded": [{"component": "rerank", "reason": "unavailable"}],
            "refusal_reason": "校验未通过",
        }
    },
}


class FakeGraph:
    """按预设事件序列回放 astream_events；末尾事件 output 作为 final 浅合并来源。"""

    def __init__(self, events):
        self._events = events
        self.received_state = None

    async def astream_events(self, state, version="v2"):
        self.received_state = state
        for ev in self._events:
            yield ev


def _sse_lines(resp):
    """拆出每个 `data: {...}\n\n` 负载并解析为 dict。"""
    out = []
    for block in resp.text.split("\n\n"):
        line = block.strip()
        if line.startswith("data: "):
            out.append(json.loads(line[len("data: ") :]))
    return out


def _types(events):
    return [e["type"] for e in events]


@pytest.fixture
def client(monkeypatch):
    """不进入 lifespan，直接注入 FakeGraph。"""
    monkeypatch.setitem(app_module.GRAPH, "graph", FakeGraph([]))
    return TestClient(app)


def test_chat_streams_full_protocol_order(client):
    app_module.GRAPH["graph"] = FakeGraph(
        [ROUTE_START, ROUTE_END, RETRIEVE_START, RETRIEVE_END, GENERATE_END]
    )
    resp = client.post("/api/chat", json={"query": "测试市本科补贴", "history": []})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers["cache-control"] == "no-cache"

    evs = _sse_lines(resp)
    types = _types(evs)
    # node(retrieve start/end) → answer → citations → trace → final
    assert "node" in types
    answers = [e for e in evs if e["type"] == "answer"]
    assert answers == [{"type": "answer", "content": "本科补贴10000元 [1]"}]
    assert types[-2] == "trace"
    assert types[-1] == "final"
    final = evs[-1]
    assert final["content"] == "本科补贴10000元 [1]"
    assert final["refusal"] is False
    # citations 事件携带 Chunk 序列化结果
    cites = [e for e in evs if e["type"] == "citations"]
    assert cites and cites[0]["items"][0]["doc_no"] == "A"
    assert "token" not in types


def test_chat_retrieved_event_grouped_into_items(client):
    chunks = [
        Chunk(
            chunk_id="1",
            text="",
            city="测试市",
            doc_no="A号",
            doc_title="文件A",
            article_no="段落1",
            validity="有效",
            source_url="https://example.gov/a",
            score=0.4,
        ),
        Chunk(
            chunk_id="2",
            text="",
            city="测试市",
            doc_no="A号",
            doc_title="文件A",
            article_no="段落2",
            validity="有效",
            source_url="https://example.gov/a",
            score=0.7,
        ),
    ]
    retrieve_end = {
        "event": "on_chain_end",
        "name": "retrieve",
        "tags": [],
        "data": {"output": {"chunks": chunks}},
    }
    app_module.GRAPH["graph"] = FakeGraph(
        [ROUTE_START, ROUTE_END, RETRIEVE_START, retrieve_end, GENERATE_END]
    )
    resp = client.post("/api/chat", json={"query": "测试市本科补贴", "history": []})
    retrieved = [e for e in _sse_lines(resp) if e["type"] == "retrieved"]
    assert retrieved and retrieved[0] == {
        "type": "retrieved",
        "items": [
            {
                "doc_no": "A号",
                "title": "文件A",
                "url": "https://example.gov/a",
                "articles": ["段落1", "段落2"],
                "score": 0.7,
            }
        ],
    }


def test_chat_trace_node_reports_duration(client):
    app_module.GRAPH["graph"] = FakeGraph(
        [ROUTE_START, ROUTE_END, RETRIEVE_START, RETRIEVE_END, GENERATE_END]
    )
    resp = client.post("/api/chat", json={"query": "测试市本科补贴", "history": []})
    trace_nodes = [e for e in _sse_lines(resp) if e["type"] == "trace_node"]
    names = [e["node"] for e in trace_nodes]
    # route 与 retrieve 都有 on_chain_start→on_chain_end，应各自产一条 trace_node
    assert "route" in names and "retrieve" in names
    assert all("duration_ms" in e and e["trace_id"] for e in trace_nodes)
    # 末尾 trace 汇总引用相同 trace_id 且聚合节点数
    trace = [e for e in _sse_lines(resp) if e["type"] == "trace"][-1]
    assert trace["trace_id"] == trace_nodes[0]["trace_id"]
    # trace.nodes 是 trace_node 事件的精简投影（node + duration_ms）
    assert trace["nodes"] == [
        {"node": e["node"], "duration_ms": e["duration_ms"]} for e in trace_nodes
    ]


def test_chat_degraded_and_refusal_exposed(client):
    app_module.GRAPH["graph"] = FakeGraph(
        [ROUTE_START, ROUTE_END, RETRIEVE_START, RETRIEVE_END, GENERATE_END_DEGRADED]
    )
    resp = client.post("/api/chat", json={"query": "测试市本科补贴", "history": []})
    evs = _sse_lines(resp)
    degraded = [e for e in evs if e["type"] == "degraded"]
    assert degraded == [{"type": "degraded", "component": "rerank", "reason": "unavailable"}]
    final = evs[-1]
    assert final["refusal"] is True
    trace = [e for e in evs if e["type"] == "trace"][-1]
    assert trace["degraded_count"] == 1


def test_chat_stream_exception_sanitized(client):
    class BoomGraph(FakeGraph):
        async def astream_events(self, state, version="v2"):
            yield ROUTE_START
            raise RuntimeError("database password: secret")

    app_module.GRAPH["graph"] = BoomGraph([])
    resp = client.post("/api/chat", json={"query": "测试市本科补贴", "history": []})
    assert resp.status_code == 200  # SSE 流中途出错不切 HTTP 状态
    err = [e for e in _sse_lines(resp) if e["type"] == "error"][0]
    assert "secret" not in err["message"]
    assert err["message"] == "服务暂时不可用，请稍后重试。"


def test_chat_request_validation_rejects_blank(client):
    # 空 query 在端点入口就被 pydantic 拦截，422 而非进入流
    assert client.post("/api/chat", json={"query": "   "}).status_code == 422
    assert client.post("/api/chat", json={}).status_code == 422


def test_chat_state_carries_city_when_provided(client):
    captured = {}

    class SpyGraph(FakeGraph):
        async def astream_events(self, state, version="v2"):
            captured["state"] = state
            return
            yield  # 使其成为 async generator

    app_module.GRAPH["graph"] = SpyGraph([])
    client.post("/api/chat", json={"query": "本科补贴", "city": "西安", "history": []})
    assert captured["state"]["query"] == "本科补贴"
    assert captured["state"]["city"] == "西安"


def test_chat_state_carries_recent_history(client):
    graph = FakeGraph([])
    app_module.GRAPH["graph"] = graph
    history = [{"query": f"问题{i}", "answer": f"回答{i}"} for i in range(5)]

    client.post("/api/chat", json={"query": "申请条件呢", "history": history})

    assert graph.received_state["history"] == history[-4:]


def test_corpus_returns_metadata_rows(client):
    resp = client.get("/api/corpus")
    assert resp.status_code == 200
    body = resp.json()
    assert "docs" in body and isinstance(body["docs"], list)
    assert body["docs"]  # 合成夹具至少一行
    assert "doc_no" in body["docs"][0]


def test_healthz_ok(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
