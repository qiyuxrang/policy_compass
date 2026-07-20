from policy_compass.evaluation.run_eval import metric_summary, percentile, score_case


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


def test_compare_requires_both_versions():
    case = {
        "type": "compare",
        "expect_doc_no": "NEW",
        "forbidden_doc_no": "OLD",
        "expect_answer_contains": ["300元", "400元"],
    }
    both = {
        "final_answer": "旧版300元，新版400元 [1][2]",
        "citations": [{"doc_no": "NEW"}, {"doc_no": "OLD"}],
        "refusal_reason": None,
    }
    one = {
        "final_answer": "400元 [1]",
        "citations": [{"doc_no": "NEW"}],
        "refusal_reason": None,
    }
    assert score_case(case, both)["passed"]
    s = score_case(case, one)
    assert not s["passed"] and not s["citation_hit"]


def test_metric_summary_counts_applicable_metrics():
    rows = [
        {
            "case": {"type": "qa", "expect_doc_no": "A", "expect_answer_contains": ["10000"]},
            "score": {
                "passed": True,
                "citation_hit": True,
                "answer_match": True,
                "no_forbidden": True,
                "refusal_ok": True,
            },
        },
        {
            "case": {"type": "refusal"},
            "score": {
                "passed": False,
                "citation_hit": True,
                "answer_match": True,
                "no_forbidden": True,
                "refusal_ok": False,
            },
        },
    ]
    assert metric_summary(rows) == {
        "case_pass": (1, 2),
        "citation_hit": (1, 1),
        "answer_match": (1, 1),
        "refusal_ok": (0, 1),
    }


def test_percentile_uses_nearest_rank():
    assert percentile([1.0, 2.0, 3.0], 0.5) == 2.0
    assert percentile([1.0, 2.0, 3.0], 0.95) == 3.0
