"""环境配置：所有外部服务地址、密钥、模型名集中于此，入口处先 load_dotenv。"""

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "http://localhost:3000/v1")
    )
    llm_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "sk-not-set"))
    llm_model: str = field(default_factory=lambda: os.getenv("MODEL_NAME", "gpt-4o"))
    embed_base_url: str = field(
        default_factory=lambda: os.getenv("EMBED_BASE_URL", "https://api.siliconflow.cn/v1")
    )
    embed_api_key: str = field(default_factory=lambda: os.getenv("EMBED_API_KEY", ""))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "BAAI/bge-m3"))
    rerank_base_url: str = field(
        default_factory=lambda: os.getenv("RERANK_BASE_URL", "https://api.siliconflow.cn/v1")
    )
    rerank_api_key: str = field(default_factory=lambda: os.getenv("RERANK_API_KEY", ""))
    rerank_model: str = field(
        default_factory=lambda: os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    )
    milvus_uri: str = field(
        default_factory=lambda: os.getenv("MILVUS_URI", "http://localhost:19530")
    )
    collection: str = field(default_factory=lambda: os.getenv("MILVUS_COLLECTION", "policy_chunks"))
    embed_dim: int = 1024  # bge-m3 稠密向量维度


def get_settings() -> Settings:
    return Settings()
