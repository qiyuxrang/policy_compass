# 政策罗盘（PolicyCompass）设计文档

> 状态：设计已获用户批准（2026-07-09）。实施计划见 `260709-policy-compass-plan.md`。

## 0. 背景与核心痛点

应届生跨城求职时的政策信息困境：

- **散**：落户、租房补贴、就业见习补贴等政策分散在各市人社局、公安局、住建等多个部门网站，检索成本高
- **变**：政策年年修订、新旧版本并存，网络攻略常基于已废止文件，照做白跑
- **虚**：通用大模型直接回答此类问题会编造金额与申领条件，且无法给出文件依据

系统解法：官方文件语料 + 官方时效标注做检索过滤 + 引用溯源 + 依据不足即拒答。

**项目双重目标**：(1) 求职作品集项目——面向 AI 应用工程师岗位，展示进阶 RAG 工程能力（区别于用户第一个项目 mcp-tool-market 的基础 RAG）；(2) 语料收集过程真实服务于用户本人跨城求职。

**商业叙事**：付费方为高校就业指导中心、人才服务机构、政务热线智能化改造。差异化 = 时效感知与版本对比，是现有政务问答机器人普遍缺失的能力。

## 1. 范围

**覆盖**：北上广深杭 + 西安共 6 城的应届生就业/人才政策（落户、租房/生活补贴、就业见习补贴）。

**MVP 功能（核心 + 质量 + 版本对比）**：

- 问答 + 结构化引用（文件名/发文字号/条款号/原文摘录/URL）
- 时效过滤：默认只依据现行有效文件，废止文件自动排除
- 版本冲突消解：新旧文件同时命中时基于现行版回答并说明替代关系
- 地域路由：问题带城市→元数据过滤；地域相关但未指明城市→主动反问
- 拒答机制：检索依据不足时明确拒答，不编造
- 混合检索（BM25 + 向量 + RRF）+ 重排
- LangGraph 自纠错：检索评分→不足则改写查询重试（≤2 次）
- 版本对比问答："2025 和 2026 年 X 城补贴有什么变化" → 结构化对比 + 双版本引用
- RAGAS 评测 + 自建 30 题标注集，指标有量化达标线

**明确不做（防蔓延）**：as-of 历史时点查询、政策版本链可视化、多轮对话记忆、爬虫、用户系统。

## 2. 总体架构

```
数据层  data/raw/（政策原文）+ data/metadata.csv（时效元数据，官方标注人工登记）
  ↓ ingest（解析 → 条款切块 → 双索引写入）
索引层  Milvus（bge-m3 稠密向量）+ 进程内 BM25（jieba 分词）
  ↓
检索层  过滤下推双路检索 → RRF 融合 → bge-reranker 重排
  ↓
编排层  LangGraph 状态机（route/clarify/retrieve/grade/rewrite/generate/verify/compare）
  ↓
服务层  FastAPI + SSE 流式（统一事件协议）
展示层  原生 HTML/JS 聊天界面（节点时间线 + 逐 token 正文 + 引用卡片）
评测层  30 题标注集 + RAGAS + 时效/拒答专项指标
```

外部依赖：LLM（用户中转站，OpenAI 兼容）、Embedding bge-m3 与 Reranker bge-reranker-v2-m3（硅基流动 API）、Milvus（Docker）。

## 3. 数据层

### 3.1 语料收集规范（用户执行，AI 辅助检索）

- 来源优先级：各市规范性文件库（自带有效性标注）> 人社局/公安户政官网 > 人才服务网 > 官方公众号解读（仅作理解辅助，不入库）
- 规模：6 城 × 6–10 份 ≈ 40 份，手工下载，不写爬虫
- 收集同时登记元数据表并起草评测题（问题 + 标准答案 + 出处）

### 3.2 元数据表 `data/metadata.csv`

| 字段 | 说明 |
|------|------|
| city | 城市 |
| doc_title | 文件名 |
| doc_no | 发文字号（主键） |
| publish_date / effective_date | 发布/施行日期 |
| validity | 有效 / 废止 / 被修改（以官方标注为准） |
| supersedes | 本文件替代的旧文件字号（录入时只填这一列） |
| superseded_by | 由 ingest 自动回写，禁止手工填 |
| source_url | 原文链接 |
| file | data/raw/ 下的相对路径 |

**版本关联单向录入规则**：新文件行填 `supersedes=旧字号`，ingest 自动回写旧行 `validity=废止、superseded_by=新字号`。单一事实来源，避免手工改两处不一致。ingest 校验 supersedes 指向的字号必须存在，否则报错拒绝入库。

### 3.3 切块策略

- 按条款边界切块（正则识别"第X条/（一）（二）/一、二、"层级），超长条款（>800 字符）按句边界二分
- 每块注入上下文前缀：`[文件名·发文字号·条款号]`
- chunk 元数据从文件行全量继承并冗余入索引（city/validity/doc_no/...），检索时零 join
- 测试语料用合成夹具（虚构"测试市"，避免真实政策错误传播）；演示语料必须是用户核实过的真实文件

### 3.4 增量更新

- `python -m policy_compass.ingest --all`：全量重建
- `python -m policy_compass.ingest --doc <发文字号>`：单文件增量（Milvus 按 doc_no expr 先删后插；BM25 进程内全量重建，语料小成本可忽略）

## 4. 检索层

### 4.1 流程与过滤下推

```
query → BM25（元数据先筛语料子集再打分）──┐ 各 top20
      → Milvus filtered search（boolean expr）┴→ RRF(k=60) → rerank top20→top5 → 装配
```

过滤（城市 + validity）**下推到检索阶段执行，禁止后过滤**——后过滤会让 top_k 被无效结果挤占、召回不稳定。这是面试考点，代码注释中说明理由。

### 4.2 接口

```python
def retrieve(query: str, city: str | None = None,
             include_expired: bool = False, top_k: int = 5) -> list[Chunk]
```

`include_expired=True` 仅供 compare 路径使用（对比需要旧版）。

### 4.3 降级与熔断（简化熔断器）

- 硅基流动调用统一封装：超时 5s、重试 1 次；连续 3 次失败 → 熔断 60s
- 熔断期间：embedding 失败 → BM25-only；rerank 失败 → 用 RRF 序
- 熔断状态经 SSE `degraded` 事件显式暴露；LLM 失败 → `error` 事件，不静默

### 4.4 jieba 领域词典

- `data/userdict.txt` 约百词：应届生、积分落户、人才引进、生活补贴、见习补贴、非上海生源、发文字号前缀（沪人社规/京人社发…）等
- 同义词映射表（落户=入户=户口迁入）供 rewrite 节点使用

## 5. 编排层（LangGraph）

### 5.1 State

```python
class GraphState(TypedDict):
    # 输入
    query: str
    history: list[dict]                # MVP 单轮，字段预留
    # 路由
    intent: Literal["qa", "compare", "clarify", "chitchat"]
    city: str | None                   # None 且问题地域相关 → clarify
    compare_targets: list[str]         # 对比对象（年份/城市）
    # 检索
    rewritten_query: str | None
    rewrite_count: int                 # 上限 2，防循环
    chunks: list[Chunk]
    grade: Literal["sufficient", "insufficient"] | None
    # 生成与校验
    draft_answer: str | None
    citations: list[Citation]          # {doc_no, title, article_no, quote, url}
    verify_result: Literal["pass", "fail"] | None
    verify_feedback: str | None        # 校验失败原因，注入重生成 prompt（实施阶段补充）
    regenerated: bool                  # 已重生成一次则不再循环
    # 输出
    final_answer: str | None
    refusal_reason: str | None         # 依据不足 / 闲聊 / 超范围
```

### 5.2 流转

```
route（意图分类 + 城市抽取，LLM 结构化输出）
 ├─ 城市缺失且地域相关 → clarify（反问城市，本轮结束）
 ├─ qa → retrieve → grade
 │        ├─ insufficient → rewrite（≤2 次）→ retrieve …仍不足 → 拒答
 │        └─ sufficient → generate（带引用）→ verify
 │                          ├─ pass → final
 │                          └─ fail → 重生成 1 次 → 仍 fail → 降级输出原文摘录
 ├─ compare → 识别对比维度 → 双版本检索（include_expired=True）→ 结构化对比 + 双引用 → verify
 └─ chitchat → 礼貌拒绝
```

- 冲突消解：qa 命中同主题新旧文件时，将版本链元数据注入生成 prompt，要求基于现行有效版回答并说明"X 已被 Y 废止"
- LLM 结构化输出解析失败：重试 1 次，仍失败走保守路径（qa 直检索）

### 5.3 verify 双保险

1. **规则层（零成本先跑）**：正则抽取答案中金额/数字/条款号并归一化（"1万"↔"10000"），逐个核对存在于所引 chunk 原文；引用 doc_no 必须属于本轮 chunks 且（qa 路径）validity=有效
2. **LLM 层（语义兜底）**：NLI 式自检，逐句判断是否被引用支持，输出 unsupported 列表

任一 fail → 携原因重生成 1 次 → 仍 fail → 降级输出：仅引用原文摘录并注明"以下为文件原文"。

## 6. 服务层

### 6.1 API

- `POST /api/chat`：SSE 流式问答（body: `{query, city?}`）
- `GET /api/corpus`：语料清单与版本链（前端展示用）
- `GET /healthz`：健康检查

### 6.2 SSE 事件协议

```
{"type":"node","node":"route|retrieve|grade|rewrite|generate|verify|compare","status":"start|end","detail":{...}}
{"type":"clarify","content":"请问你想查询哪个城市？"}
{"type":"token","content":"..."}
{"type":"citations","items":[{doc_no,title,article_no,quote,url}]}
{"type":"degraded","component":"embedding|rerank","reason":"circuit_open"}
{"type":"final","content":"...","refusal":false}
{"type":"error","message":"..."}
```

### 6.3 异步统一规范

- 全链路 `async def`：FastAPI → LangGraph `astream` → LangChain `ainvoke`
- `httpx.AsyncClient` 模块级单例，连接池复用（修正 mcp-tool-market 每请求新建 client 的问题）
- CPU 同步操作（jieba/BM25/正则）<10ms 直接调用；超阈值用 `asyncio.to_thread`
- pymilvus 优先 `AsyncMilvusClient`，版本不支持则 `asyncio.to_thread` 包装（实现时确认）

## 7. 前端

原生 HTML/JS 单页（复用 mcp-tool-market 前端模式）：节点时间线（LangGraph 流转过程可视化）、逐 token 正文、引用卡片（可展开原文摘录与链接）、降级警示条、城市选择器。

## 8. 评测

### 8.1 标注集（`policy_compass/evaluation/testset.json`，30 题）

- 20 常规 QA：问题 + 标准答案 + 必须命中的出处（doc_no + 条款）
- 5 时效陷阱题：库中存在已废止旧版干扰，断言不得引用旧版
- 5 拒答题：库外问题，断言明确拒答

### 8.2 指标与达标线（基线跑完后允许校准，达标才写进简历）

| 指标 | 达标线 |
|------|--------|
| faithfulness | ≥ 0.85 |
| answer_relevancy | ≥ 0.80 |
| context_precision | ≥ 0.75 |
| context_recall | ≥ 0.80 |
| 时效陷阱题 | 5/5 不引用废止文件（一票否决） |
| 拒答准确率 | ≥ 4/5 |
| 常规 QA 引用命中率 | ≥ 90%（18/20） |
| P95 端到端延迟 | ≤ 15s |

产出 `evaluation/report.md`（README 引用其结论）。

## 9. 工程化

### 9.1 目录结构

```
policy-compass/
├── .agentdocs/                # AI 代理文档（索引 + 设计 + 计划）
├── data/
│   ├── raw/<city>/            # 政策原文（用户收集）
│   ├── metadata.csv
│   └── userdict.txt
├── policy_compass/            # 单一顶层包
│   ├── ingest/                # 解析、切块、索引写入、版本回写
│   ├── retrieval/             # BM25/Dense/RRF/rerank/熔断
│   ├── graph/                 # LangGraph 节点与装配
│   ├── app/                   # FastAPI + SSE + static/
│   └── evaluation/            # 标注集 + RAGAS runner
├── tests/                     # unit / integration 分 marker
├── docker-compose.yml
├── pyproject.toml             # ruff + pytest 配置
├── requirements.txt
├── run.py                     # 开发模式一键启动
└── README.md                  # 面向人类：架构图 + 演示 + 评测结论
```

约束：单文件 ≤1000 行；代码注释用中文，简明专业。

### 9.2 docker-compose

Milvus 官方 standalone 三件套（etcd + minio + milvus，`mem_limit: 2g`，healthcheck 走 9091 `/healthz`）+ app（`depends_on: condition: service_healthy`）；volumes 持久化索引与语料。开发模式 `python run.py` 直连本地 Milvus 容器。

### 9.3 测试分层（pytest markers）

- `unit`（默认跑，零外部依赖）：切块边界、RRF、过滤表达式、数字归一化、版本回写
- `integration`（`-m integration`）：retrieval 对真实本地 Milvus 跑合成小语料；graph 层 mock LLM 覆盖全部分支（clarify/拒答/重写循环/熔断降级/verify 失败降级…）
- `eval`（`-m eval`，手动，需 API key）：30 题 + RAGAS → report.md
- 质量门槛：ruff check + format + unit 测试全绿方可提交
- CI（可选加分）：GitHub Actions 跑 lint + unit，integration 用 service container 起 Milvus

### 9.4 提交规范

小步提交，一个功能点一个 commit（feat/fix/test/docs 前缀）——积累真实开发历史，这本身是简历叙事的一部分。

## 10. 时间计划（12–14 天）

| 天 | 内容 |
|----|------|
| D1–2 | 语料收集（用户）+ 元数据表 + 评测题起草；并行：仓库骨架、合成测试夹具 |
| D3–4 | ingest：解析、条款切块、双索引、版本回写 |
| D5–6 | 检索层：hybrid + RRF + rerank + 过滤 + 熔断，unit 测试 |
| D7–9 | LangGraph 全流程 + graph 分支测试 |
| D10 | FastAPI + SSE + 前端 |
| D11–12 | 评测跑分与调优（切块参数/top_k/rerank 阈值） |
| D13–14 | README、docker-compose 验证、简历更新（合并 mcp 两条目 + 新增本项目）、缓冲 |

## 11. 风险与对策

| 风险 | 对策 |
|------|------|
| 真实语料收集慢于预期 | 开发全程用合成夹具解耦；演示语料最低 2 城 × 5 份也成立 |
| Milvus Windows 首次搭建磨合 | 官方 compose 原样起步；受阻超半天则临时切 FAISS 接口兼容层（retrieval 接口已隔离） |
| 硅基流动 API 配额/稳定性 | 熔断降级路径保证可演示；评测跑分错峰执行 |
| RAGAS 指标不达标 | 达标线允许基线后校准；调参优先级：切块 > top_k > rerank 阈值 |
