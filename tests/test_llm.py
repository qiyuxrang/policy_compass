import httpx
from openai import APIConnectionError, APIStatusError, NotFoundError

from policy_compass.graph.llm import LLM, parse_json_block


def test_parse_plain_json():
    assert parse_json_block('{"a": 1}') == {"a": 1}


def test_parse_fenced_json():
    assert parse_json_block('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_garbage_returns_none():
    assert parse_json_block("抱歉我无法输出") is None


async def test_ainvoke_text_streams_and_joins_chunks():
    class Chunk:
        def __init__(self, content):
            self.content = content

    class FakeChat:
        config = None

        async def astream(self, messages, config=None):
            self.config = config
            yield Chunk("政")
            yield Chunk("策")

    llm = LLM(chat_model=FakeChat())

    assert await llm.ainvoke_text("x", tags=["answer"]) == "政策"
    assert llm.chat.config == {"tags": ["answer"]}


def _make_404():
    """构造一个带 404 response 的 NotFoundError，模拟 DeepSeek 偶发 404。"""
    req = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    resp = httpx.Response(404, request=req, text='{"error":{"message":"not found"}}')
    return NotFoundError("Error code: 404", response=resp, body=None)


async def test_ainvoke_json_retries_on_transient_404(monkeypatch):
    """DeepSeek v4 后端偶发 404，ainvoke_json 应自动重试而非把 404 抛给上层。"""
    calls = {"n": 0}

    class FakeChat:
        async def ainvoke(self, messages):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _make_404()
            return type("R", (), {"content": '{"intent": "qa"}'})()

    llm = LLM(chat_model=FakeChat())
    # 退避压到 0，避免测试里真实 sleep
    monkeypatch.setattr(llm, "_backoff", 0.0)
    data = await llm.ainvoke_json("x")
    assert data == {"intent": "qa"}
    assert calls["n"] == 2  # 首次 404 被吞，第二次成功


async def test_ainvoke_json_gives_up_after_max_retries(monkeypatch):
    """连续 transient 失败应在重试上限后抛出，交由上层降级逻辑处理。"""
    calls = {"n": 0}

    class FakeChat:
        async def ainvoke(self, messages):
            calls["n"] += 1
            raise _make_404()

    llm = LLM(chat_model=FakeChat())
    monkeypatch.setattr(llm, "_backoff", 0.0)
    raised = False
    try:
        await llm.ainvoke_json("x")
    except NotFoundError:
        raised = True
    assert raised
    assert calls["n"] == llm._max_retries + 1


async def test_ainvoke_text_retries_on_transient_404(monkeypatch):
    calls = {"n": 0}

    class Chunk:
        def __init__(self, content):
            self.content = content

    class FakeChat:
        async def astream(self, messages, config=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _make_404()
            yield Chunk("政")
            yield Chunk("策")

    llm = LLM(chat_model=FakeChat())
    monkeypatch.setattr(llm, "_backoff", 0.0)
    assert await llm.ainvoke_text("x") == "政策"
    assert calls["n"] == 2


async def test_ainvoke_json_does_not_retry_on_non_transient(monkeypatch):
    """非 transient 错误（如鉴权 401）不应重试，直接抛出。"""
    calls = {"n": 0}

    class FakeChat:
        async def ainvoke(self, messages):
            calls["n"] += 1
            req = httpx.Request("POST", "https://x")
            resp = httpx.Response(401, request=req, text="{}")
            raise APIStatusError("401", response=resp, body=None)

    llm = LLM(chat_model=FakeChat())
    monkeypatch.setattr(llm, "_backoff", 0.0)
    try:
        await llm.ainvoke_json("x")
    except APIStatusError:
        pass
    assert calls["n"] == 1  # 401 不重试


async def test_retry_and_parse_counters_track_llm_instability(monkeypatch):
    """stats 计数器为评测取证用：瞬时错误重试与 JSON 解析重试分开统计。"""
    calls = {"n": 0}

    class FakeChat:
        async def ainvoke(self, messages):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _make_404()
            content = "抱歉，输出如下" if calls["n"] == 2 else '{"a": 1}'
            return type("R", (), {"content": content})()

    llm = LLM(chat_model=FakeChat())
    monkeypatch.setattr(llm, "_backoff", 0.0)
    assert await llm.ainvoke_json("x") == {"a": 1}
    assert llm.stats == {"transient_retries": 1, "parse_retries": 1}


async def test_ainvoke_text_retries_on_stream_read_error(monkeypatch):
    """流式读取中途断连抛裸 httpx.ReadError（str 为空），必须按瞬时错误重试。"""
    calls = {"n": 0}

    class Chunk:
        def __init__(self, content):
            self.content = content

    class FakeChat:
        async def astream(self, messages, config=None):
            calls["n"] += 1
            yield Chunk("政")
            if calls["n"] == 1:
                raise httpx.ReadError("")  # openai SDK 不包装流中途的传输层错误
            yield Chunk("策")

    llm = LLM(chat_model=FakeChat())
    monkeypatch.setattr(llm, "_backoff", 0.0)
    assert await llm.ainvoke_text("x") == "政策"
    assert calls["n"] == 2


async def test_ainvoke_json_retries_on_connection_error(monkeypatch):
    """连接级错误（网络抖动）也属 transient，应重试。"""
    calls = {"n": 0}

    class FakeChat:
        async def ainvoke(self, messages):
            calls["n"] += 1
            if calls["n"] == 1:
                raise APIConnectionError(request=httpx.Request("POST", "https://x"))
            return type("R", (), {"content": '{"a": 1}'})()

    llm = LLM(chat_model=FakeChat())
    monkeypatch.setattr(llm, "_backoff", 0.0)
    assert await llm.ainvoke_json("x") == {"a": 1}
    assert calls["n"] == 2
