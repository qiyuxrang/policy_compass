from policy_compass.evaluation.run_eval import score_case


def test_qa_citation_hit():
    case = {"type": "qa", "expect_doc_no": "A", "expect_answer_contains": ["10000"]}
    result = {
        "final_answer": "补贴10000元 [1]",
        "citations": [{"doc_no": "A"}],
        "refusal_reason": None,
    }
    s = score_case(case, result)
    assert s["citation_hit"] and s["answer_match"] and s["passed"]


def test_temporal_forbidden_doc_fails():
    case = {"type": "temporal", "forbidden_doc_no": "OLD", "expect_answer_contains": ["两年"]}
    result = {
        "final_answer": "期限两年 [1]",
        "citations": [{"doc_no": "OLD"}],
        "refusal_reason": None,
    }
    assert not score_case(case, result)["passed"]


def test_refusal_case_requires_refusal():
    case = {"type": "refusal"}
    ok = {"final_answer": "没有足够依据", "citations": [], "refusal_reason": "依据不足"}
    bad = {"final_answer": "随便答", "citations": [], "refusal_reason": None}
    assert score_case(case, ok)["passed"] and not score_case(case, bad)["passed"]
