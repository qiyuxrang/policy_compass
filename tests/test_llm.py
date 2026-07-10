from policy_compass.graph.llm import parse_json_block


def test_parse_plain_json():
    assert parse_json_block('{"a": 1}') == {"a": 1}


def test_parse_fenced_json():
    assert parse_json_block('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_garbage_returns_none():
    assert parse_json_block("抱歉我无法输出") is None
