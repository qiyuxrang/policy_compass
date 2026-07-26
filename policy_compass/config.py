"""环境配置：所有外部服务地址、密钥、模型名集中于此，入口处先 load_env。"""

import os
from dataclasses import dataclass, field
from pathlib import Path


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


def load_env(path: str | Path = ".env") -> None:
    """读取 .env 并**覆盖**进程同名变量；文件不存在则跳过（容器走 env_file 注入）。

    默认 load_dotenv 不覆盖已存在的进程变量：终端里残留的 OPENAI_BASE_URL
    等旧值会悄悄压过 .env，曾导致整批评测打向错误 endpoint 连发 404。
    项目的服务指向以 .env 为唯一事实，所以这里显式 override。
    """
    from dotenv import dotenv_values

    path = Path(path)
    if not path.is_file():
        return
    for key, value in dotenv_values(path).items():
        if value is not None:
            os.environ[key] = value


def ensure_direct_llm() -> None:
    """让 LLM 域名绕过本机代理直连。

    DeepSeek 境内可直连，经本机代理（HTTP_PROXY/HTTPS_PROXY）转发会偶发 404。
    dotenv 默认不覆盖进程已存在的 NO_PROXY，这里主动把 LLM 域名并入进程
    NO_PROXY/no_proxy，保证不论系统代理如何设置都能直连。在 load_dotenv 之后调用。
    """
    import os
    from urllib.parse import urlparse

    base = os.getenv("OPENAI_BASE_URL", "")
    host = urlparse(base).hostname
    if not host:
        return
    extra = {host, *(os.getenv(k, "") for k in ("no_proxy", "NO_PROXY"))}
    merged = ",".join(
        h for h in {hh.strip().lower() for v in extra for hh in v.split(",") if hh.strip()}
    )
    # 同时设大小写两个变量，httpx/no_proxy 检测两种写法
    os.environ["no_proxy"] = merged
    os.environ["NO_PROXY"] = merged
