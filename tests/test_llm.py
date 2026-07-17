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
