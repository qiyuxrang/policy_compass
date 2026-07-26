"""单独复现评测失败用例，判断是偶发还是系统性问题。

用法：
  .venv/Scripts/python scripts/rerun_failed_cases.py
  .venv/Scripts/python scripts/rerun_failed_cases.py --rounds 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from dotenv import dotenv_values

# 项目未安装为包，需把项目根加入 sys.path 才能 import policy_compass
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from policy_compass.evaluation.run_eval import score_case  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TESTSET = ROOT / "policy_compass" / "evaluation" / "testset.json"
DEFAULT_IDS = ["qa-08", "qa-17", "qa-24", "compare-01"]


async def run_case(graph, case: dict) -> dict:
    state = {"query": case["query"], "history": case.get("history", [])}
    if case.get("city"):
        state["city"] = case["city"]
    t0 = time.perf_counter()
    # 与 run_eval 一致：DeepSeek 偶发 404 时退避重跑整条，避免误判为答案质量失败
    out = None
    for attempt in range(4):
        try:
            out = await graph.ainvoke(state)
            break
        except Exception as exc:
            msg = str(exc).lower()
            transient = "404" in msg or "connection" in msg or "timeout" in msg
            if not transient or attempt == 3:
                raise
            await asyncio.sleep(2.0 * (attempt + 1))
    latency = time.perf_counter() - t0
    result = {
        "final_answer": out.get("final_answer"),
        "citations": [asdict(c) for c in out.get("citations", [])],
        "refusal_reason": out.get("refusal_reason"),
        "regenerated": out.get("regenerated"),
        "degraded": out.get("degraded"),
    }
    score = score_case(case, result)
    return {"latency": latency, "result": result, "score": score}


async def main(ids: list[str], rounds: int, gap: float) -> None:
    import os

    # 用 dotenv_values 显式覆盖：保证 .env 的 NO_PROXY 写入进程 env（默认 load_dotenv 不覆盖系统值）
    for _k, _v in dotenv_values(ROOT / ".env").items():
        if _v is not None:
            os.environ[_k] = _v

    from policy_compass.config import ensure_direct_llm

    ensure_direct_llm()
    from policy_compass.app.main import GRAPH, app, lifespan

    cases = {
        c["id"]: c
        for c in json.loads(TESTSET.read_text(encoding="utf-8"))["cases"]
        if c["id"] in ids
    }
    missing = [i for i in ids if i not in cases]
    if missing:
        raise SystemExit(f"用例不存在: {missing}")

    summary: dict[str, list[bool]] = {i: [] for i in ids}
    async with lifespan(app):
        for r in range(1, rounds + 1):
            print(f"\n===== round {r}/{rounds} =====")
            for i, cid in enumerate(ids):
                if i or r > 1:
                    await asyncio.sleep(gap)
                case = cases[cid]
                print(f"[run] {cid}: {case['query']}")
                try:
                    row = await run_case(GRAPH["graph"], case)
                except Exception as exc:
                    print(f"  EXC {type(exc).__name__}: {str(exc)[:120]}")
                    summary[cid].append(False)
                    continue
                ok = row["score"]["passed"]
                summary[cid].append(ok)
                ans = (row["result"]["final_answer"] or "")[:100].replace("\n", " ")
                print(
                    f"  {'PASS' if ok else 'FAIL'} {row['latency']:.1f}s "
                    f"score={row['score']} refusal={row['result'].get('refusal_reason')!r}"
                )
                print(f"  answer: {ans!r}")
                if case.get("expect_answer_contains"):
                    final = row["result"]["final_answer"] or ""
                    hit = [k for k in case["expect_answer_contains"] if k in final]
                    miss = [k for k in case["expect_answer_contains"] if k not in final]
                    print(f"  keywords hit={hit} miss={miss}")

    print("\n===== summary =====")
    for cid, flags in summary.items():
        n, p = len(flags), sum(flags)
        tag = "稳定通过" if p == n else ("稳定失败" if p == 0 else "偶发")
        print(f"{cid}: {p}/{n} pass  ({tag})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=DEFAULT_IDS)
    ap.add_argument("--rounds", type=int, default=2, help="每个用例重复轮数")
    ap.add_argument("--gap", type=float, default=2.0, help="用例间隔秒")
    args = ap.parse_args()
    asyncio.run(main(args.ids, args.rounds, args.gap))
