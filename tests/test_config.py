from policy_compass.config import load_env


def test_load_env_overrides_stale_process_values(tmp_path, monkeypatch):
    """进程残留的旧值必须被 .env 覆盖：不同终端启动不应改变服务指向。"""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_BASE_URL=https://api.deepseek.com\nEMBED_MODEL=bge-m3\n", encoding="utf-8"
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.deepseek.com/anthropic")
    monkeypatch.delenv("EMBED_MODEL", raising=False)

    load_env(env_file)

    import os

    assert os.environ["OPENAI_BASE_URL"] == "https://api.deepseek.com"
    assert os.environ["EMBED_MODEL"] == "bge-m3"


def test_load_env_missing_file_is_noop(tmp_path, monkeypatch):
    """容器内没有 .env 文件（配置走 env_file 注入），应静默跳过。"""
    monkeypatch.setenv("OPENAI_BASE_URL", "https://from-env-file-injection")

    load_env(tmp_path / ".env")

    import os

    assert os.environ["OPENAI_BASE_URL"] == "https://from-env-file-injection"
