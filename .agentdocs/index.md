# 文档索引

## 当前任务文档
`workflow/260709-policy-compass-design.md` - 政策罗盘（PolicyCompass）设计文档：时效感知的应届生政策问答 RAG 系统。改动任何模块前必读。
`workflow/260709-policy-compass-plan.md` - 分阶段实施计划（Phase 0-6，TDD 逐任务），执行与续期会话必读；每完成一个 Task 勾选对应 checkbox。
`workflow/260709-recovery-runbook.md` - Bash 故障恢复手册：预置文件的验证、分组补提交顺序与后续流程，故障恢复后执行一次即删。

## 项目文档
`../docs/interview-qa.md` - 面试问答复习稿（17 问推荐话术），涉及项目讲法、指标数字时必读并保持与代码/report 同步（仅本地，不入库）

## 全局重要记忆
- 本项目是用户（2026 届应届生）求职 AI 应用工程师的第二个作品集项目，定位"进阶 RAG"，与第一个项目 mcp-tool-market（基础 RAG）形成叙事递进；时间盒 12–14 天，防功能蔓延。
- 测试语料一律用合成夹具（虚构"测试市"）；演示语料必须是用户核实过的真实政策文件，禁止编造政策内容。
- 元数据 `superseded_by` 列由 ingest 自动回写，禁止手工填写。
- 小步提交：一个功能点一个 commit，积累真实开发历史（用户上一项目因一次性提交被指出时间线风险）。
- 演示语料已从合成夹具切换为西安真实政策 8 份（含 1 份合成废止版用于版本链）；新语料入库前必须过 crawl_candidates.csv 人工时效复核（validity_status/valid_until/checked_on/review_note），官网列表页标注不可作为有效性证据，必须核对正文执行期条款。
- 评测基线：45 条全通过（qa 29 / temporal 5 / refusal 5 / followup 5 / compare 1），run_eval 带达标线硬门禁（不达标非零退出）；当前 P95 13.3s 达成 ≤15s 门禁，单例最大 38.7s 仍作为长尾优化观察项。
- SSE 协议已无 token 事件：校验通过后一次性下发完整 answer 事件（伪流式已移除，面试话术同步至 docs/interview-qa.md 第 12 问）。
- 质量门槛：ruff check + format + unit 测试全绿方可提交。统一用 `.venv/Scripts/python -m ruff` / `.venv/Scripts/python -m pytest` 调用——项目未安装为包，裸 `pytest` 会因 import path 找不到 policy_compass。
