from policy_compass.graph.numcheck import extract_amounts, unsupported_amounts


def test_extract_normalizes_wan():
    assert extract_amounts("补贴1万元") == {(10000.0, "元")}
    assert extract_amounts("发放15000元") == {(15000.0, "元")}
    assert extract_amounts("比例为80%") == {(80.0, "%")}


def test_wan_equals_plain_number():
    # “1万”与“10000”归一化后等价——设计文档的硬性要求
    assert extract_amounts("1万元") == extract_amounts("10000元")


def test_unsupported_detects_fabricated_amount():
    quotes = ["[A·1号·第二条] 本科生发放生活补贴10000元"]
    assert unsupported_amounts("本科补贴20000元", quotes) == {(20000.0, "元")}
    assert unsupported_amounts("本科补贴1万元", quotes) == set()


def test_no_amounts_passes():
    assert unsupported_amounts("请携带身份证办理", ["原文"]) == set()
