"""端到端评测：跑标注集 → 专项指标（引用命中/时效/拒答）→ report.md。
RAGAS 指标需要真实 API（faithfulness 等），装了 ragas 且带 --ragas 才跑。
用法：python -m policy_compass.evaluation.run_eval [--ragas]
"""

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

TESTSET = Path(__file__).parent / "testset.json"
REPORT = Path(__file__).parent / "report.md"


def score_case(case: dict, result: dict) -> dict:
    """单例打分。result 需含 final_answer/citations(list[dict])/refusal_reason。"""
    answer = result.get("final_answer") or ""
    cited = {c["doc_no"] for c in result.get("citations", [])}
    refused = bool(result.get("refusal_reason"))
    s = {"citation_hit": True, "answer_match": True, "no_forbidden": True, "refusal_ok": True}
    if case["type"] == "refusal":
        s["refusal_ok"] = refused
    else:
        if case.get("expect_doc_no"):
            s["citation_hit"] = case["expect_doc_no"] in cited
        if case.get("forbidden_doc_no"):
            s["no_forbidden"] = case["forbidden_doc_no"] not in cited
        if case.get("expect_answer_contains"):
            s["answer_match"] = all(k in answer for k in case["expect_answer_contains"])
    s["passed"] = all(s.values())
    return s


async def run_all(use_ragas: bool, limit: int | None = None) -> None:
    from dotenv import load_dotenv

    load_dotenv()
    from policy_compass.app.main import GRAPH, app, lifespan  # 复用装配逻辑

    cases = json.loads(TESTSET.read_text(encoding="utf-8"))["cases"]
    if limit:
        cases = cases[:limit]
    rows, latencies = [], []
    async with lifespan(app):
        for case in cases:
            print(f"[eval] {case['id']} {case['query']}")
            t0 = time.perf_counter()
            state = {"query": case["query"], "history": []}
            if case.get("city"):
                state["city"] = case["city"]
            out = await GRAPH["graph"].ainvoke(state)
            latencies.append(time.perf_counter() - t0)
            result = {
                "final_answer": out.get("final_answer"),
                "citations": [asdict(c) for c in out.get("citations", [])],
                "refusal_reason": out.get("refusal_reason"),
            }
            rows.append({"case": case, "result": result, "score": score_case(case, result)})
    _write_report(rows, latencies, use_ragas)


def _write_report(rows, latencies, use_ragas) -> None:
    by_type: dict[str, list] = {}
    for r in rows:
        by_type.setdefault(r["case"]["type"], []).append(r["score"]["passed"])
    lines = ["# 评测报告\n", "| 类型 | 通过 | 达标线 |", "|------|------|--------|"]
    gates = {"qa": "≥90%", "temporal": "5/5 一票否决", "refusal": "≥4/5", "compare": "参考"}
    for t, passed in by_type.items():
        lines.append(f"| {t} | {sum(passed)}/{len(passed)} | {gates.get(t, '-')} |")
    p95 = statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 2 else latencies[0]
    lines.append(f"\nP95 延迟：{p95:.1f}s（达标线 ≤15s）\n")
    fails = [r for r in rows if not r["score"]["passed"]]
    if fails:
        lines.append("## 未通过用例\n")
        for r in fails:
            ans = repr(r["result"]["final_answer"])[:120]
            lines.append(f"- **{r['case']['id']}**: {r['score']} → {ans}")
    if use_ragas:
        lines.append(
            "\n## RAGAS\n（真实语料就位后填充：faithfulness/answer_relevancy/"
            "context_precision/recall，见实施计划 Task 5.1 说明）"
        )
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[eval] 报告已写入 {REPORT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ragas", action="store_true", help="附加 RAGAS 四指标（需真实 API）")
    ap.add_argument("--limit", type=int, help="只跑前 N 条，用于快速冒烟")
    args = ap.parse_args()
    asyncio.run(run_all(args.ragas, args.limit))
