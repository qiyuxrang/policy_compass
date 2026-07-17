import pytest
from pydantic import ValidationError

from policy_compass.app.main import (
    ChatRequest,
    client_error_message,
    event_to_sse,
    retrieved_to_sse,
    verified_answer_events,
)
from policy_compass.models import Chunk


def test_node_start_mapped():
    ev = {"event": "on_chain_start", "name": "retrieve", "tags": [], "data": {}}
    expected = {"type": "node", "node": "retrieve", "status": "start", "detail": {}}
    assert event_to_sse(ev) == expected


def test_unverified_answer_token_is_not_mapped():
    class Chunk_:
        content = "补"

    ev = {
        "event": "on_chat_model_stream",
        "name": "ChatOpenAI",
        "tags": ["answer"],
        "data": {"chunk": Chunk_()},
    }
    assert event_to_sse(ev) is None


def test_only_verified_answer_is_chunked_for_client():
    assert list(verified_answer_events("补贴10000元 [1]", chunk_size=4)) == [
        {"type": "token", "content": "补贴10"},
        {"type": "token", "content": "000元"},
        {"type": "token", "content": " [1]"},
    ]
    with pytest.raises(ValueError):
        list(verified_answer_events("答案", chunk_size=0))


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


def test_retrieved_event_groups_chunks_by_document():
    chunks = [
        Chunk(
            chunk_id="1",
            text="",
            city="西安",
            doc_no="市人社发〔2021〕24号",
            doc_title="关于进一步落实一次性创业补贴政策的通知",
            article_no="段落1",
            validity="有效",
            source_url="https://example.gov/a",
            score=0.4,
        ),
        Chunk(
            chunk_id="2",
            text="",
            city="西安",
            doc_no="市人社发〔2021〕24号",
            doc_title="关于进一步落实一次性创业补贴政策的通知",
            article_no="段落2",
            validity="有效",
            source_url="https://example.gov/a",
            score=0.7,
        ),
    ]

    ev = retrieved_to_sse({"chunks": chunks})

    assert ev == {
        "type": "retrieved",
        "items": [
            {
                "doc_no": "市人社发〔2021〕24号",
                "title": "关于进一步落实一次性创业补贴政策的通知",
                "url": "https://example.gov/a",
                "articles": ["段落1", "段落2"],
                "score": 0.7,
            }
        ],
    }


def test_unknown_event_ignored():
    ev = {"event": "on_retriever_start", "name": "x", "tags": [], "data": {}}
    assert event_to_sse(ev) is None


def test_rate_limit_error_sanitized():
    msg = client_error_message(RuntimeError("Error code: 429 free-models-per-day"))
    assert "免费模型额度" in msg
    assert "free-models-per-day" not in msg


def test_unexpected_error_does_not_leak_details():
    msg = client_error_message(RuntimeError("database password: secret"))
    assert msg == "服务暂时不可用，请稍后重试。"
    assert "secret" not in msg


def test_chat_request_strips_and_limits_input():
    assert ChatRequest(query="  西安补贴  ").query == "西安补贴"
    assert ChatRequest(query="好").query == "好"
    with pytest.raises(ValidationError):
        ChatRequest(query=" ")
    with pytest.raises(ValidationError):
        ChatRequest(query="西安补贴", history=[{}] * 21)
    with pytest.raises(ValidationError):
        ChatRequest(query="西安补贴", history=[{"answer": "x" * 10_001}])
