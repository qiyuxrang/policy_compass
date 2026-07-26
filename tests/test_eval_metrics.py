from policy_compass.evaluation.run_eval import gate_failures, metric_summary, percentile, score_case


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


def test_followup_scores_like_qa():
    case = {
        "type": "followup",
        "expect_doc_no": "A",
        "expect_answer_contains": ["秦云就业"],
    }
    result = {
        "final_answer": "通过秦云就业申请 [1]",
        "citations": [{"doc_no": "A"}],
        "refusal_reason": None,
    }
    assert score_case(case, result)["passed"]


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


def test_gate_failures_enforces_quality_and_coverage():
    rows = []
    for kind, count in (("qa", 10), ("temporal", 5), ("followup", 5), ("refusal", 5)):
        rows.extend({"case": {"type": kind}, "score": {"passed": True}} for _ in range(count))
    assert gate_failures(rows, [1.0, 15.0]) == []

    next(r for r in rows if r["case"]["type"] == "followup")["score"]["passed"] = False
    assert "followup 未达到 5/5" in gate_failures(rows, [1.0])
    next(r for r in rows if r["case"]["type"] == "followup")["score"]["passed"] = True

    rows[0]["score"]["passed"] = False
    rows[1]["score"]["passed"] = False
    assert gate_failures(rows[:-1], [16.0]) == [
        "qa < 90%",
        "refusal 未达到 4/5",
        "P95 > 15s",
    ]
