# 政策罗盘

面向应届生的时效感知政策问答系统。它不只生成答案，还会展示检索路径、引用政策原文，并在依据不足时拒答或降级为原文摘录。

![政策罗盘回答界面](docs/images/policy-compass-answer.png)

## 项目亮点

- **可信回答**：金额规则校验与 LLM 逐句审校结合，失败后重生成，连续失败则只返回原文。
- **时效感知**：默认过滤非现行文件；版本对比路径允许召回历史文件，避免新旧政策混用。
- **混合检索**：BM25 与 Milvus 稠密召回经 RRF 融合，可选 rerank；外部服务不可用时自动降级。
- **过程可见**：LangGraph 节点通过 SSE 实时映射到前端；检索文档、节点耗时、trace id 与校验后的完整答案均可观察。
- **工程闭环**：离线测试、真实 API 评测（45 条标注集 + 达标线硬门禁）、Docker Compose、健康检查和 GitHub Actions 均已落地。

当前演示语料为 8 份西安市公开政策文件，覆盖职业技能培训、社保补贴、一次性创业补贴和就业见习等主题；每份原文都经过人工时效复核，过期文件显式标注废止或被修改，用于时效感知评测。

## 三分钟演示

按顺序提问即可覆盖三条核心能力：

1. `西安新一轮职业技能培训政策执行到什么时候？`：展示混合检索、时效过滤、校验后答案与政策引用。
2. `重点面向哪些人群？`：展示基于最近会话的轻量追问补全。
3. `西安本科生买房契税优惠是多少？`：展示知识边界与依据不足拒答。

面试讲解建议聚焦一个设计目标：政策问答的首要问题不是“能回答”，而是“回答能被核验，失败方式可控”。

## 系统架构

```mermaid
flowchart LR
    U[浏览器] -->|POST /api/chat| A[FastAPI]
    A -->|SSE| U
    A --> R[意图路由]
    R --> H[BM25 + Milvus]
    H --> F[RRF + 可选重排]
    F --> G[相关性评分]
    G -->|充分| N[生成答案]
    G -->|不足| W[查询改写]
    W --> H
    N --> V[规则校验 + LLM 审校]
    V -->|通过| C[答案 + 引用]
    V -->|首次失败| N
    V -->|再次失败| D[原文摘录降级]
```

一次请求的关键约束：

- 查询最多改写 1 次，防止图无限循环（评测显示二次改写命中率无提升，纯增延迟）。
- 普通问答只允许引用 `validity=有效` 的文件。
- 答案中的金额必须能在引用片段中找到。
- Embedding、rerank 或 LLM 限流时会显式返回降级事件。

## 技术选型

| 层次 | 实现 | 选择原因 |
|---|---|---|
| API | FastAPI + Pydantic | 异步 SSE 进度、可信结果分块与输入边界校验 |
| Agent 编排 | LangGraph | 分支、重试与降级路径可测试 |
| 关键词检索 | BM25 + jieba | 中文政策名称和条款关键词召回稳定 |
| 向量检索 | Milvus | 元数据过滤下推，支持城市与有效性筛选 |
| 融合与重排 | RRF + 可选 reranker | 外部重排失败时仍保留确定性结果 |
| 前端 | 原生 HTML/CSS/JS | 单页面演示无需前端构建链，SSE 状态直接可见 |
| 交付 | Docker Compose + GitHub Actions | 本地依赖可复现，提交自动执行静态检查与测试 |

## 快速启动

要求 Python 3.11+ 与 Docker Desktop。

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
Copy-Item .env.example .env
docker compose up -d milvus
.venv\Scripts\python -m policy_compass.ingest --all
docker compose up -d --build app
```

打开 `http://localhost:8080/`。服务探针位于 `GET /healthz`。

也可以在开发模式启动应用：

```powershell
docker compose up -d milvus
.venv\Scripts\python run.py
```

## 配置

`.env` 使用兼容 OpenAI 协议的模型与 Embedding 服务：

```env
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_API_KEY=你的LLM密钥
MODEL_NAME=deepseek-v4-pro

EMBED_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBED_API_KEY=你的Embedding密钥
EMBED_MODEL=text-embedding-v4

RERANK_BASE_URL=
RERANK_API_KEY=
RERANK_MODEL=
MILVUS_URI=http://localhost:19530
```

`RERANK_*` 可留空，系统会保留 RRF 排序并跳过 rerank。密钥只放在 `.env`，该文件已被 Git 忽略。

## 质量验证

```powershell
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m pytest -q
node policy_compass/app/static/stream.js
```

默认测试不依赖外部 API 或 Milvus。完整图分支使用 Fake LLM 与 Fake Retriever 验证，外部依赖测试通过 `integration` 和 `eval` marker 隔离。

真实 API 端到端评测：

```powershell
.venv\Scripts\python -m policy_compass.evaluation.run_eval
# 快速冒烟
.venv\Scripts\python -m policy_compass.evaluation.run_eval --limit 5
```

结果写入 [`policy_compass/evaluation/report.md`](policy_compass/evaluation/report.md)。runner 输出类型通过率、引用命中率、答案关键点命中率、拒答准确率、禁用文档规避率，以及平均延迟、P50、P95 和最大延迟；全量跑还会执行达标线硬门禁（qa≥90%、temporal 与 followup 全通过、refusal≥4/5、P95≤15s），不达标直接非零退出。

当前基线（45 条：qa 29 / temporal 5 / refusal 5 / followup 5 / compare 1）：用例通过率 45/45，引用命中 40/40，关键点命中 40/40，禁用文档规避 5/5，拒答准确 5/5。延迟 P50 6.3s / P95 18.3s——P95 超出 15s 目标线，长尾主要来自 DeepSeek 偶发 404 的退避重试，是当前明确的待优化项，不掩盖。

## 关键取舍与边界

- 前端保持零构建链，因为当前只有一个工作台页面；出现多路由或多人协作需求时再引入组件框架。
- 熔断器是进程内状态，适合单实例演示；多实例部署时应迁移到共享状态或服务网格。
- 当前没有企业级鉴权、租户隔离和审计日志。接入真实企业数据前必须补齐，不在演示项目中伪造这些能力。
- 语料范围目前只有西安，界面会明确显示该边界；扩展城市时只需增加元数据与原文并重新 ingest。

## 目录结构

```text
policy_compass/
├─ app/          FastAPI、SSE 协议与前端工作台
├─ graph/        LangGraph 状态、节点、提示词和校验规则
├─ ingest/       政策解析、切块、元数据与索引构建
├─ retrieval/    BM25、Milvus、RRF、rerank 与熔断降级
└─ evaluation/   标注集、指标 runner 与评测报告
tests/           离线单测与图分支测试
data/            元数据、用户词典和本地原文
```
