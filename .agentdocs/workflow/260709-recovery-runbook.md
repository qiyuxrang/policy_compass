# 恢复执行手册（Bash 故障期间的预置文件验证与补提交）

> 背景：2026-07-09~10 平台安全分类器故障，Bash/WebSearch 不可用。实施计划 Task 0.1–6.1 的
> **全部代码文件**已按计划原文预置落盘但**未经运行验证、未提交**（Task 6.2 真实语料与 6.3 README
> 除外）。本手册在 Bash 恢复后执行一次，然后删除本文件。
> 第一批（0.1–2.2、3.1）已通过 spec 静态审查；第二批（2.3–6.1）审查结论见本文末尾。

## 第一步：初始化与依赖

```bash
cd "C:/Users/BJRunner/Desktop/policy-compass"
git init -b main
git config user.name "qiyuxrang" && git config user.email "2964672920@qq.com"
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
```

## 第二步：质量门（全量验证预置文件）

```bash
.venv/Scripts/python -m ruff check .
.venv/Scripts/python -m ruff format .        # 首次允许 format 落盘修正
.venv/Scripts/python -m pytest -q            # unit 全量，预期 ~40 passed
.venv/Scripts/python -m pytest -m integration tests/integration/test_graph.py -q  # 9 个图分支测试（无外部依赖）
```

任何失败：先修复再提交，修复并入对应 commit。test_dense.py 需 Milvus 起来后单独跑：
`docker compose up -d milvus && .venv/Scripts/python -m pytest -m integration tests/integration/test_dense.py -q`

## 第三步：按逻辑顺序分组提交

| 顺序 | 范围 | commit message |
|------|------|----------------|
| 1 | .agentdocs/ | docs: 政策罗盘设计文档与实施计划 |
| 2 | pyproject.toml requirements.txt .gitignore .env.example policy_compass/**/__init__.py | chore: 项目脚手架与质量工具链 |
| 3 | policy_compass/models.py policy_compass/config.py tests/test_models.py | feat: 共享数据模型与环境配置 |
| 4 | tests/fixtures/ | test: 合成测试市语料夹具（版本链） |
| 5 | policy_compass/ingest/metadata.py tests/test_metadata.py | feat: 元数据加载校验与版本关联自动回写 |
| 6 | policy_compass/ingest/parser.py tests/test_parser.py | feat: 多格式政策原文解析 |
| 7 | policy_compass/ingest/chunker.py tests/test_chunker.py | feat: 条款感知切块与上下文前缀 |
| 8 | policy_compass/retrieval/breaker.py tests/test_breaker.py | feat: 简化熔断器 |
| 9 | policy_compass/retrieval/fusion.py tests/test_fusion.py data/userdict.txt | feat: RRF融合与领域词典 |
| 10 | policy_compass/graph/numcheck.py tests/test_numcheck.py | feat: 金额归一化与支持性核对（verify规则层） |
| 11 | policy_compass/retrieval/bm25.py tests/test_bm25.py | feat: BM25检索与过滤下推 |
| 12 | policy_compass/retrieval/embedder.py policy_compass/retrieval/rerank.py tests/test_embed_rerank.py | feat: Embedding与Rerank客户端（熔断降级） |
| 13 | policy_compass/ingest/indexer.py policy_compass/ingest/__main__.py policy_compass/retrieval/dense.py tests/integration/test_dense.py | feat: Milvus索引写入、稠密检索与ingest CLI |
| 14 | policy_compass/retrieval/retriever.py tests/test_retriever.py | feat: 检索总编排（双路召回+RRF+重排+降级） |
| 15 | policy_compass/graph/prompts.py policy_compass/graph/llm.py tests/test_llm.py | feat: 全量中文prompt与LLM封装 |
| 16 | policy_compass/graph/state.py policy_compass/graph/nodes.py policy_compass/graph/build.py tests/integration/test_graph.py | feat: LangGraph全流程（路由/评分/改写/生成/双保险校验/对比/降级） |
| 17 | policy_compass/app/main.py tests/test_sse_mapping.py run.py policy_compass/app/static/index.html | feat: FastAPI服务、SSE事件协议与前端单页 |
| 18 | policy_compass/evaluation/ tests/test_eval_metrics.py | feat: 评测标注集结构与专项指标runner |
| 19 | docker-compose.yml Dockerfile | feat: docker-compose部署（Milvus standalone + app） |
| 20 | .agentdocs/（本文件删除 + index 更新） | docs: 移除恢复手册 |

注：TDD 的 red 步骤因故障无法真实复现（实现与测试同时落盘），此偏差已留痕。

## 第四步：后续流程

1. 派代码质量审查子代理（BASE=commit1, HEAD=commit19，模板 requesting-code-review）
2. 端到端冒烟：`docker compose up -d milvus` → 配好 .env → `python -m policy_compass.ingest --all --data-dir tests/fixtures`（注意：夹具目录复用为演示语料时 file 路径相对 data-dir）→ `python run.py` → 浏览器问"测试市本科补贴多少钱"，核对时间线/流式/引用/时效行为
3. 实现时确认点（计划已标注）：pymilvus AsyncMilvusClient 可用性、astream_events 事件结构与 langgraph 版本的匹配、Milvus 镜像版本可用性——冒烟不过按计划注意事项调整
4. 剩余任务：Task 6.2（真实语料入库+30题标注，等用户上传）→ Task 6.3（README+GitHub 推送+简历更新）

## 与实施计划的实现级差异（spec 审查已知悉，恢复后无需重查）

- route 节点支持前端直传 city（计划 Task 4.1 注②的要求，已实现并新增 test_preset_city_overrides_clarify，图分支测试共 9 个）
- app/main.py 最终状态采集：累积 NODE_NAMES 节点 on_chain_end 的 partial output（计划注①的稳妥方案）
- GraphState 增加 degraded 字段（retrieve 节点返回值需要，SSE 层消费）
- test_embed_rerank.py 移除了计划中标注"未使用则移除"的 respx import
