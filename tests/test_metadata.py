from pathlib import Path

import pytest

from policy_compass.ingest.metadata import MetadataError, apply_supersedes, load_metadata

FIX = Path(__file__).parent / "fixtures" / "metadata.csv"


def test_load_metadata_rows():
    rows = load_metadata(FIX)
    assert len(rows) == 2
    assert rows[0].doc_no == "测人社发〔2025〕1号"


def test_apply_supersedes_rewrites_old_row():
    rows = apply_supersedes(load_metadata(FIX))
    old = next(r for r in rows if r.doc_no == "测人社发〔2025〕1号")
    assert old.validity == "废止"
    assert old.superseded_by == "测人社发〔2026〕9号"


def test_duplicate_doc_no_rejected(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text(
        FIX.read_text(encoding="utf-8").replace("〔2026〕9号", "〔2025〕1号"), encoding="utf-8"
    )
    with pytest.raises(MetadataError, match="重复"):
        load_metadata(p)


def test_supersedes_target_must_exist(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text(
        FIX.read_text(encoding="utf-8").replace(
            "测人社发〔2025〕1号,,https", "不存在的字号,,https"
        ),
        encoding="utf-8",
    )
    with pytest.raises(MetadataError, match="supersedes"):
        apply_supersedes(load_metadata(p))
