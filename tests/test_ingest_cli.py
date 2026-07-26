from pathlib import Path
from types import SimpleNamespace

import pytest

from policy_compass.ingest.__main__ import ingest_targets
from policy_compass.ingest.indexer import upsert_doc
from policy_compass.models import Chunk


async def test_multiple_documents_share_one_async_run():
    metas = [
        SimpleNamespace(doc_no="A", file="a.txt"),
        SimpleNamespace(doc_no="B", file="b.txt"),
    ]
    embedded = []
    inserted = []

    def read_text(path):
        return path.stem

    def make_chunks(text, meta):
        return [SimpleNamespace(text=f"{meta.doc_no}:{text}")]

    async def embed_texts(texts):
        embedded.append(texts)
        return [[float(len(embedded))]]

    def upsert_doc(client, doc_no, chunks, vectors):
        inserted.append((client, doc_no, vectors))
        return len(chunks)

    await ingest_targets(
        metas,
        Path("data"),
        "milvus",
        read_text=read_text,
        make_chunks=make_chunks,
        embed_texts=embed_texts,
        upsert_doc=upsert_doc,
    )

    assert embedded == [["A:a"], ["B:b"]]
    assert [item[1] for item in inserted] == ["A", "B"]


def test_upsert_validates_vector_count_before_touching_milvus():
    class Client:
        def __getattr__(self, name):
            raise AssertionError(f"Milvus should not be called: {name}")

    chunk = Chunk("A-0", "正文", "测试市", "A", "文件A", "第一条", "有效")
    with pytest.raises(ValueError):
        upsert_doc(Client(), "A", [chunk], [])
