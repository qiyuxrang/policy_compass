"""端到端评测：跑标注集 → 专项指标（引用命中/时效/拒答）→ report.md。"""

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

TESTSET = Path(__file__).parent / "testset.json"
REPORT = Path(__file__).parent / "report.md"
LAST_RUN = Path(__file__).parent / "last_run.jsonl"  # 每用例节点耗时/重试取证工件


def is_transient_error(exc: Exception) -> bool:
    """用例级重跑判定：传输层断连按类型识别（httpx.ReadError 的 str 是空串），
    其余保留消息匹配兜底（LangGraph 会把底层异常包进自家类型抛出）。"""
    import httpx

    if isinstance(exc, httpx.TransportError):
        return True
    msg = str(exc).lower()
    return "404" in msg or "connection" in msg or "timeout" in msg or "readerror" in msg


def score_case(case: dict, result: dict) -> dict:
    """单例打分。result 需含 final_answer/citations(list[dict])/refusal_reason。

    类型语义：
    - qa：命中现行文号、覆盖关键点、不引用禁用文件
    - temporal：普通问答不得引用废止文件（一票否决），且必须引用现行文件
    - compare：版本对比必须同时引用新旧两版，旧版不计为禁用
    - refusal：依据不足时拒答
    """
    answer = result.get("final_answer") or ""
    cited = {c["doc_no"] for c in result.get("citations", [])}
    refused = bool(result.get("refusal_reason"))
    ctype = case["type"]
    s = {"citation_hit": True, "answer_match": True, "no_forbidden": True, "refusal_ok": True}
    if ctype == "refusal":
        s["refusal_ok"] = refused
    elif ctype == "compare":
        # 对比路径必须引用新旧两版；旧版不作为禁用项
        expect = {case["expect_doc_no"], case["forbidden_doc_no"]}
        s["citation_hit"] = expect.issubset(cited)
        if case.get("expect_answer_contains"):
            s["answer_match"] = all(k in answer for k in case["expect_answer_contains"])
    else:  # qa、temporal
        if case.get("expect_doc_no"):
            s["citation_hit"] = case["expect_doc_no"] in cited
        if case.get("forbidden_doc_no"):
            s["no_forbidden"] = case["forbidden_doc_no"] not in cited
        if case.get("expect_answer_contains"):
            s["answer_match"] = all(k in answer for k in case["expect_answer_contains"])
    s["passed"] = all(s.values())
    return s


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * p)
    return ordered[index]


def metric_summary(rows: list[dict]) -> dict[str, tuple[int, int]]:
    metrics = {
        "case_pass": [],
        "citation_hit": [],
        "answer_match": [],
        "no_forbidden": [],
        "refusal_ok": [],
    }
    for row in rows:
        case = row["case"]
        score = row["score"]
        metrics["case_pass"].append(score["passed"])
        if case["type"] in ("qa", "temporal", "followup") and case.get("expect_doc_no"):
            metrics["citation_hit"].append(score["citation_hit"])
        if case["type"] == "compare":
            metrics["citation_hit"].append(score["citation_hit"])
        if case["type"] != "refusal" and case.get("expect_answer_contains"):
            metrics["answer_match"].append(score["answer_match"])
        # compare 允许引用旧版做对比，no_forbidden 仅对 qa/temporal 统计
        if case["type"] in ("qa", "temporal", "followup") and case.get("forbidden_doc_no"):
            metrics["no_forbidden"].append(score["no_forbidden"])
        if case["type"] == "refusal":
            metrics["refusal_ok"].append(score["refusal_ok"])
    return {name: (sum(values), len(values)) for name, values in metrics.items() if values}


def latency_evidence(rows: list[dict], top_n: int = 5) -> dict:
    """P95 归因证据：最慢 top_n 用例的节点耗时与重试，加全局按节点聚合。"""
    node_totals: dict[str, int] = {}
    total_retries = 0
    for r in rows:
        trace = r.get("trace") or {}
        for n in trace.get("nodes", []):
            node_totals[n["node"]] = node_totals.get(n["node"], 0) + n["duration_ms"]
        total_retries += (trace.get("llm_stats") or {}).get("transient_retries", 0)
    slowest = []
    for r in sorted(rows, key=lambda r: r["latency"], reverse=True)[:top_n]:
        trace = r.get("trace") or {}
        nodes: dict[str, int] = {}
        for n in trace.get("nodes", []):
            nodes[n["node"]] = nodes.get(n["node"], 0) + n["duration_ms"]
        slowest.append(
            {
                "id": r["case"]["id"],
                "latency_s": round(r["latency"], 1),
                "nodes": nodes,
                "transient_retries": (trace.get("llm_stats") or {}).get("transient_retries", 0),
                "parse_retries": (trace.get("llm_stats") or {}).get("parse_retries", 0),
                "attempts": trace.get("attempts", 1),
            }
        )
    return {
        "slowest": slowest,
        "node_totals_ms": dict(sorted(node_totals.items(), key=lambda kv: -kv[1])),
        "total_transient_retries": total_retries,
    }


def gate_failures(rows: list[dict], latencies: list[float]) -> list[str]:
    by_type = {
        kind: [r["score"]["passed"] for r in rows if r["case"]["type"] == kind]
        for kind in ("qa", "temporal", "refusal", "followup")
    }
    failures = []
    qa = by_type["qa"]
    if not qa or sum(qa) / len(qa) < 0.9:
        failures.append("qa < 90%")
    temporal = by_type["temporal"]
    if len(temporal) < 5 or not all(temporal):
        failures.append("temporal 未达到 5/5")
    refusal = by_type["refusal"]
    if len(refusal) < 5 or sum(refusal) < 4:
        failures.append("refusal 未达到 4/5")
    followup = by_type["followup"]
    if len(followup) < 5 or not all(followup):
        failures.append("followup 未达到 5/5")
    if percentile(latencies, 0.95) > 15:
        failures.append("P95 > 15s")
    return failures


async def _run_graph_traced(graph, state: dict) -> tuple[dict, list[dict]]:
    """跑一条用例并采集节点耗时。与 app.main 的 SSE 采集同构，但离线无客户端。"""
    from policy_compass.app.main import NODE_NAMES

    final: dict = {}
    nodes: list[dict] = []
    started: dict[str, float] = {}
    async for ev in graph.astream_events(state, version="v2"):
        kind, name = ev.get("event"), ev.get("name")
        if kind == "on_chain_start" and name in NODE_NAMES:
            started[name] = time.perf_counter()
        if (
            kind == "on_chain_end"
            and name in NODE_NAMES
            and isinstance(ev.get("data", {}).get("output"), dict)
        ):
            if name in started:
                elapsed = round((time.perf_counter() - started.pop(name)) * 1000)
                nodes.append({"node": name, "duration_ms": elapsed})
            final.update(ev["data"]["output"])
    return final, nodes


async def run_all(limit: int | None = None, case_gap: float = 2.0) -> None:
    """跑评测集。case_gap 是用例间隔秒数，用于跨过 DeepSeek 短时连发 404 窗口。"""
    from policy_compass.config import ensure_direct_llm, load_env

    load_env()
    ensure_direct_llm()
    from policy_compass.app.main import GRAPH, app, lifespan  # 复用装配逻辑

    cases = json.loads(TESTSET.read_text(encoding="utf-8"))["cases"]
    if limit:
        cases = cases[:limit]
    rows, latencies = [], []
    async with lifespan(app):
        llm = GRAPH["llm"]
        for i, case in enumerate(cases):
            if i and case_gap > 0:
                await asyncio.sleep(case_gap)
            print(f"[eval] {case['id']} {case['query']}")
            t0 = time.perf_counter()
            stats0 = dict(llm.stats)
            state = {"query": case["query"], "history": case.get("history", [])}
            if case.get("city"):
                state["city"] = case["city"]
            # 用例级重试：DeepSeek 偶发 404 时退避重跑整条，不让整批评测中断
            out, nodes, last_exc, attempts = None, [], None, 0
            for attempt in range(4):
                attempts = attempt + 1
                try:
                    out, nodes = await _run_graph_traced(GRAPH["graph"], state)
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if not is_transient_error(exc) or attempt == 3:
                        raise
                    wait = 2.0 * (attempt + 1)
                    print(f"  [retry {attempt + 1}] {type(exc).__name__}: 等待 {wait:.0f}s 后重试")
                    await asyncio.sleep(wait)
            if last_exc is not None:
                raise last_exc
            latency = time.perf_counter() - t0
            latencies.append(latency)
            result = {
                "final_answer": out.get("final_answer"),
                "citations": [asdict(c) for c in out.get("citations", [])],
                "refusal_reason": out.get("refusal_reason"),
            }
            rows.append(
                {
                    "case": case,
                    "result": result,
                    "score": score_case(case, result),
                    "latency": latency,
                    "trace": {
                        "nodes": nodes,
                        "llm_stats": {k: llm.stats[k] - stats0[k] for k in llm.stats},
                        "attempts": attempts,
                    },
                }
            )
            print(f"  -> {'PASS' if rows[-1]['score']['passed'] else 'FAIL'} {latency:.1f}s")
    _write_last_run(rows)
    _write_report(rows, latencies)
    if limit is None and (failures := gate_failures(rows, latencies)):
        raise SystemExit("评测未达标: " + "; ".join(failures))


def _write_last_run(rows) -> None:
    """逐用例落盘取证工件：节点耗时、LLM 重试、用例级重跑次数。"""
    with LAST_RUN.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {
                        "id": r["case"]["id"],
                        "type": r["case"]["type"],
                        "latency_s": round(r["latency"], 2),
                        "passed": r["score"]["passed"],
                        **r["trace"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"[eval] 取证工件已写入 {LAST_RUN}")


def _write_report(rows, latencies) -> None:
    by_type: dict[str, list] = {}
    for r in rows:
        by_type.setdefault(r["case"]["type"], []).append(r["score"]["passed"])
    lines = ["# 评测报告\n", "| 类型 | 通过 | 达标线 |", "|------|------|--------|"]
    gates = {
        "qa": "≥90%",
        "temporal": "全通过 一票否决",
        "refusal": "≥4/5",
        "followup": "全通过",
        "compare": "参考",
    }
    for t, passed in by_type.items():
        lines.append(f"| {t} | {sum(passed)}/{len(passed)} | {gates.get(t, '-')} |")
    lines.extend(
        [
            "\n## 指标总览\n",
            "| 指标 | 结果 | 说明 |",
            "|------|------|------|",
        ]
    )
    labels = {
        "case_pass": "用例通过率",
        "citation_hit": "引用命中率",
        "answer_match": "答案关键点命中率",
        "no_forbidden": "禁用文档规避率",
        "refusal_ok": "拒答准确率",
    }
    descriptions = {
        "case_pass": "所有断言同时通过",
        "citation_hit": "命中标注政策文号",
        "answer_match": "覆盖标注关键词",
        "no_forbidden": "未引用废止或禁用文件",
        "refusal_ok": "依据不足时拒答",
    }
    for name, (passed, total) in metric_summary(rows).items():
        lines.append(f"| {labels[name]} | {passed}/{total} | {descriptions[name]} |")

    p50 = percentile(latencies, 0.50)
    p95 = percentile(latencies, 0.95)
    avg = statistics.mean(latencies) if latencies else 0.0
    lines.extend(
        [
            "\n## 延迟\n",
            "| 指标 | 秒 |",
            "|------|----|",
            f"| 平均 | {avg:.1f} |",
            f"| P50 | {p50:.1f} |",
            f"| P95 | {p95:.1f} |",
            f"| 最大 | {max(latencies, default=0.0):.1f} |",
            "\n达标线：P95 ≤15s。\n",
        ]
    )
    fails = [r for r in rows if not r["score"]["passed"]]
    if fails:
        lines.append("## 未通过用例\n")
        for r in fails:
            ans = repr(r["result"]["final_answer"])[:120]
            lines.append(f"- **{r['case']['id']}** ({r['latency']:.1f}s): {r['score']} → {ans}")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[eval] 报告已写入 {REPORT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="只跑前 N 条，用于快速冒烟")
    args = ap.parse_args()
    asyncio.run(run_all(args.limit))
