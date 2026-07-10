# 文档索引

## 当前任务文档
`workflow/260709-policy-compass-design.md` - 政策罗盘（PolicyCompass）设计文档：时效感知的应届生政策问答 RAG 系统。改动任何模块前必读。
`workflow/260709-policy-compass-plan.md` - 分阶段实施计划（Phase 0-6，TDD 逐任务），执行与续期会话必读；每完成一个 Task 勾选对应 checkbox。
`workflow/260709-recovery-runbook.md` - Bash 故障恢复手册：预置文件的验证、分组补提交顺序与后续流程，故障恢复后执行一次即删。

## 全局重要记忆
- 本项目是用户（2026 届应届生）求职 AI 应用工程师的第二个作品集项目，定位"进阶 RAG"，与第一个项目 mcp-tool-market（基础 RAG）形成叙事递进；时间盒 12–14 天，防功能蔓延。
- 测试语料一律用合成夹具（虚构"测试市"）；演示语料必须是用户核实过的真实政策文件，禁止编造政策内容。
- 元数据 `superseded_by` 列由 ingest 自动回写，禁止手工填写。
- 小步提交：一个功能点一个 commit，积累真实开发历史（用户上一项目因一次性提交被指出时间线风险）。
- 质量门槛：ruff check + format + unit 测试全绿方可提交。统一用 `.venv/Scripts/python -m ruff` / `.venv/Scripts/python -m pytest` 调用——项目未安装为包，裸 `pytest` 会因 import path 找不到 policy_compass。
