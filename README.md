# 政策罗盘

时效感知的应届生政策问答 demo。当前语料包含 5 份西安市公开政策文件，支持混合检索、流式回答、引用原文、历史记录和轻量多轮追问。

![政策罗盘回答界面](docs/images/policy-compass-answer.png)

## 配置

复制 `.env.example` 为 `.env`，填入兼容 OpenAI 协议的模型服务：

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

`RERANK_*` 可留空，系统会跳过 rerank，使用 BM25 + 向量检索融合结果。

## 启动

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
docker compose up -d milvus
.venv\Scripts\python -m policy_compass.ingest --all
docker compose up -d --build app
```

浏览器打开 `http://localhost:8080/`。

## 测试

```powershell
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m pytest -q
```

真实 API 端到端评测：

```powershell
.venv\Scripts\python -m policy_compass.evaluation.run_eval
```

报告输出到 `policy_compass/evaluation/report.md`。

快速冒烟可先跑：

```powershell
.venv\Scripts\python -m policy_compass.evaluation.run_eval --limit 5
```

## 语料

- `data/metadata.csv`：政策文件索引
- `data/raw/西安/*.txt`：公开政策原文
- `data/chunks.jsonl`：ingest 生成文件，不提交
- `volumes/`：Milvus 本地数据卷，不提交
