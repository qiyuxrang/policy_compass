"""图层全分支测试：FakeLLM 按 prompt 关键词脚本化应答，FakeRetriever 固定返回。
无外部依赖，标记 integration 仅为与纯单测区分。"""

import json

import pytest

from policy_compass.graph.build import build_graph
from policy_compass.graph.nodes import _quote
from policy_compass.models import Chunk

pytestmark = pytest.mark.integration


def _chunk(cid, text, validity="有效"):
    return Chunk(
        chunk_id=cid,
        text=text,
        city="测试市",
        doc_no=cid.split("-")[0],
        doc_title=f"文件{cid[0]}",
        article_no="第二条",
        validity=validity,
    )


GOOD = _chunk("A-0", "[文件A·A号·第二条] 本科应届生发放生活补贴10000元")


def test_quote_skips_metadata_header():
    chunk = _chunk(
        "A-1",
        "[文件A·A号·段落1] 文件A\n发文字号：A号\n发布时间：2024-01-01\n正文第一句。",
    )
    assert _quote(chunk) == "正文第一句。"


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = 0

    async def retrieve(self, query, city=None, include_expired=False):
        self.calls += 1
        return self.chunks, []


class FakeLLM:
    """按 prompt 关键词返回脚本应答；answers 是 {关键词: [逐次应答]}。"""

    def __init__(self, answers: dict[str, list[str]]):
        self.answers = answers

    def _pick(self, prompt):
        for key, seq in self.answers.items():
            if key in prompt:
                return seq.pop(0) if len(seq) > 1 else seq[0]
        raise AssertionError(f"未脚本化的 prompt: {prompt[:40]}")

    async def ainvoke_json(self, prompt):
        text = self._pick(prompt)
        return json.loads(text) if text != "GARBAGE" else None

    async def ainvoke_text(self, prompt, tags=None):
        return self._pick(prompt)


class RateLimitedGenerateLLM(FakeLLM):
    async def ainvoke_text(self, prompt, tags=None):
        raise RuntimeError("Error code: 429 - free-models-per-day")


ROUTE_QA = '{"intent": "qa", "city": "测试市", "compare_targets": []}'
GRADE_OK = '{"grade": "sufficient", "reason": "ok"}'
VERIFY_OK = '{"unsupported": []}'


async def test_happy_path_qa():
    llm = FakeLLM(
        {
            "路由器": [ROUTE_QA],
            "评估器": [GRADE_OK],
            "咨询助手": ["本科补贴10000元 [1]"],
            "审校器": [VERIFY_OK],
        }
    )
    graph = build_graph(FakeRetriever([GOOD]), llm)
    out = await graph.ainvoke({"query": "测试市本科补贴多少", "history": []})
    assert out["final_answer"] == "本科补贴10000元 [1]"
    assert out["citations"][0].doc_no == "A"


async def test_generate_rate_limit_falls_back_to_quotes():
    llm = RateLimitedGenerateLLM(
        {
            "路由器": [ROUTE_QA],
            "评估器": [GRADE_OK],
            "审校器": [VERIFY_OK],
        }
    )
    graph = build_graph(FakeRetriever([GOOD]), llm)
    out = await graph.ainvoke({"query": "测试市本科补贴多少", "history": []})
    assert "额度受限" in out["final_answer"]
    assert out["citations"][0].doc_no == "A"


async def test_clarify_when_no_city():
    llm = FakeLLM({"路由器": ['{"intent": "clarify", "city": null, "compare_targets": []}']})
    graph = build_graph(FakeRetriever([GOOD]), llm)
    out = await graph.ainvoke({"query": "应届生补贴多少", "history": []})
    assert "哪个城市" in out["final_answer"]


async def test_chitchat_refused():
    llm = FakeLLM({"路由器": ['{"intent": "chitchat", "city": null, "compare_targets": []}']})
    graph = build_graph(FakeRetriever([GOOD]), llm)
    out = await graph.ainvoke({"query": "讲个笑话", "history": []})
    assert "政策" in out["final_answer"]


async def test_ack_after_policy_answer_is_not_refused():
    graph = build_graph(FakeRetriever([GOOD]), FakeLLM({}))
    out = await graph.ainvoke(
        {
            "query": "好的",
            "history": [{"query": "测试市本科补贴多少", "answer": "本科补贴10000元 [1]"}],
        }
    )
    assert out.get("refusal_reason") is None
    assert "继续追问" in out["final_answer"]


async def test_followup_retrieval_uses_previous_question():
    class SpyRetriever(FakeRetriever):
        async def retrieve(self, query, city=None, include_expired=False):
            assert "西安本科补贴多少" in query
            assert "申请条件" in query
            return await super().retrieve(query, city, include_expired)

    llm = FakeLLM(
        {
            "路由器": ['{"intent": "qa", "city": null, "compare_targets": []}'],
            "评估器": [GRADE_OK],
            "咨询助手": ["申请条件见资料 [1]"],
            "审校器": [VERIFY_OK],
        }
    )
    graph = build_graph(SpyRetriever([GOOD]), llm)
    out = await graph.ainvoke(
            {
                "query": "申请条件呢",
                "history": [{"query": "西安本科补贴多少", "answer": "本科补贴10000元 [1]"}],
            }
    )
    assert out["city"] == "西安"
    assert out["final_answer"] == "申请条件见资料 [1]"


async def test_new_topic_retrieval_ignores_previous_question():
    class SpyRetriever(FakeRetriever):
        async def retrieve(self, query, city=None, include_expired=False):
            assert "就业见习" not in query
            assert query == "社保补贴多少"
            return await super().retrieve(query, city, include_expired)

    llm = FakeLLM(
        {
            "路由器": ['{"intent": "qa", "city": null, "compare_targets": []}'],
            "评估器": [GRADE_OK],
            "咨询助手": ["社保补贴见资料 [1]"],
            "审校器": [VERIFY_OK],
        }
    )
    graph = build_graph(SpyRetriever([GOOD]), llm)
    out = await graph.ainvoke(
        {
            "query": "社保补贴多少",
            "history": [{"query": "西安就业见习补贴多少", "answer": "每人每月1200元 [1]"}],
        }
    )
    assert out["final_answer"] == "社保补贴见资料 [1]"


async def test_rewrite_loop_then_refuse():
    retriever = FakeRetriever([GOOD])
    llm = FakeLLM(
        {
            "路由器": [ROUTE_QA],
            "评估器": ['{"grade": "insufficient", "reason": "x"}'],
            "改写器": ['{"query": "改写1"}', '{"query": "改写2"}'],
        }
    )
    graph = build_graph(retriever, llm)
    out = await graph.ainvoke({"query": "冷门问题", "history": []})
    assert out["refusal_reason"] == "依据不足"
    assert retriever.calls == 3  # 原始 1 次 + 改写 2 次


async def test_verify_amount_fail_then_regenerate_pass():
    llm = FakeLLM(
        {
            "路由器": [ROUTE_QA],
            "评估器": [GRADE_OK],
            "咨询助手": ["本科补贴20000元 [1]", "本科补贴10000元 [1]"],  # 第一稿编造金额
            "审校器": [VERIFY_OK],
        }
    )
    graph = build_graph(FakeRetriever([GOOD]), llm)
    out = await graph.ainvoke({"query": "测试市本科补贴多少", "history": []})
    assert out["final_answer"] == "本科补贴10000元 [1]"  # 重生成后通过
    assert out["regenerated"] is True


async def test_verify_fail_twice_degrades_to_quotes():
    llm = FakeLLM(
        {
            "路由器": [ROUTE_QA],
            "评估器": [GRADE_OK],
            "咨询助手": ["本科补贴20000元 [1]", "本科补贴30000元 [1]"],
        }
    )
    graph = build_graph(FakeRetriever([GOOD]), llm)
    out = await graph.ainvoke({"query": "测试市本科补贴多少", "history": []})
    assert "原文摘录" in out["final_answer"]
    assert out["refusal_reason"].startswith("校验未通过")


async def test_qa_citing_expired_doc_fails_rule():
    expired = _chunk("B-0", "[文件B·B号·第二条] 硕士补贴30000元", validity="废止")
    llm = FakeLLM(
        {
            "路由器": [ROUTE_QA],
            "评估器": [GRADE_OK],
            "咨询助手": ["硕士补贴30000元 [1]", "硕士补贴30000元 [1]"],
        }
    )
    graph = build_graph(FakeRetriever([expired]), llm)
    out = await graph.ainvoke({"query": "测试市硕士补贴多少", "history": []})
    assert "原文摘录" in out["final_answer"]  # 引用废止文件被规则层拦截，两次后降级


async def test_compare_path_skips_grade_and_includes_expired():
    class SpyRetriever(FakeRetriever):
        async def retrieve(self, query, city=None, include_expired=False):
            assert include_expired is True  # 对比路径必须带旧版
            return await super().retrieve(query, city, include_expired)

    llm = FakeLLM(
        {
            "路由器": [
                '{"intent": "compare", "city": "测试市", "compare_targets": ["2025", "2026"]}'
            ],
            "对比分析师": ["补贴从10000元提高 [1]"],
            "审校器": [VERIFY_OK],
        }
    )
    graph = build_graph(SpyRetriever([GOOD]), llm)
    out = await graph.ainvoke({"query": "2025和2026补贴变化", "history": []})
    assert out["final_answer"].startswith("补贴从10000元提高")


async def test_preset_city_overrides_clarify():
    """前端直传城市时，路由的 clarify 意图降级为 qa（计划 Task 4.1 注②）。"""
    llm = FakeLLM(
        {
            "路由器": ['{"intent": "clarify", "city": null, "compare_targets": []}'],
            "评估器": [GRADE_OK],
            "咨询助手": ["本科补贴10000元 [1]"],
            "审校器": [VERIFY_OK],
        }
    )
    graph = build_graph(FakeRetriever([GOOD]), llm)
    out = await graph.ainvoke({"query": "本科补贴多少", "history": [], "city": "西安"})
    assert out["final_answer"] == "本科补贴10000元 [1]"
