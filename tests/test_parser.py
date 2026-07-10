from pathlib import Path

import pytest

from policy_compass.ingest.parser import read_text

FIX = Path(__file__).parent / "fixtures"


def test_read_txt():
    text = read_text(FIX / "raw/测试市/补贴办法2025.txt")
    assert "第二条" in text and "10000元" in text


def test_unsupported_suffix(tmp_path):
    p = tmp_path / "a.xyz"
    p.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="不支持"):
        read_text(p)
