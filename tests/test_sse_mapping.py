from policy_compass.app.main import event_to_sse


def test_node_start_mapped():
    ev = {"event": "on_chain_start", "name": "retrieve", "tags": [], "data": {}}
    expected = {"type": "node", "node": "retrieve", "status": "start", "detail": {}}
    assert event_to_sse(ev) == expected


def test_answer_token_mapped():
    class Chunk_:
        content = "补"

    ev = {
        "event": "on_chat_model_stream",
        "name": "ChatOpenAI",
        "tags": ["answer"],
        "data": {"chunk": Chunk_()},
    }
    assert event_to_sse(ev) == {"type": "token", "content": "补"}


def test_non_answer_stream_ignored():
    class Chunk_:
        content = "{"

    ev = {
        "event": "on_chat_model_stream",
        "name": "ChatOpenAI",
        "tags": [],
        "data": {"chunk": Chunk_()},
    }
    assert event_to_sse(ev) is None  # 路由/评分等 JSON 调用不透传 token


def test_unknown_event_ignored():
    ev = {"event": "on_retriever_start", "name": "x", "tags": [], "data": {}}
    assert event_to_sse(ev) is None
