"""ingest CLI：--all 全量重建；--doc <发文字号> 单文件增量。
流程：加载元数据 → supersedes 回写并落盘 → 解析 → 切块 → 向量化 → 写索引。"""

import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv


async def ingest_targets(
    targets,
    data_dir: Path,
    client,
    *,
    read_text,
    make_chunks,
    embed_texts,
    upsert_doc,
) -> None:
    """在同一个事件循环内完成多文档向量化与入库。"""
    for meta in targets:
        text = read_text(data_dir / meta.file)
        chunks = make_chunks(text, meta)
        vectors = await embed_texts([c.text for c in chunks])
        n = upsert_doc(client, meta.doc_no, chunks, vectors)
        print(f"[ingest] {meta.doc_no} -> {n} chunks")


async def run_ingest(args) -> None:
    # import 放在 load_dotenv 之后，确保模块级配置读到 .env
    from policy_compass.ingest.chunker import make_chunks
    from policy_compass.ingest.indexer import get_milvus, upsert_doc
    from policy_compass.ingest.metadata import apply_supersedes, load_metadata, save_metadata
    from policy_compass.ingest.parser import read_text
    from policy_compass.retrieval import embedder

    data_dir = Path(args.data_dir)
    rows = apply_supersedes(load_metadata(data_dir / "metadata.csv"))
    save_metadata(rows, data_dir / "metadata.csv")

    targets = rows if args.all else [r for r in rows if r.doc_no == args.doc]
    if not targets:
        raise SystemExit(f"未找到文件: {args.doc}")

    try:
        await ingest_targets(
            targets,
            data_dir,
            get_milvus(),
            read_text=read_text,
            make_chunks=make_chunks,
            embed_texts=embedder.embed_texts,
            upsert_doc=upsert_doc,
        )
    finally:
        await embedder.close_client()


def main() -> None:
    load_dotenv()
    from policy_compass.config import ensure_direct_llm

    ensure_direct_llm()

    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true", help="全量重建")
    g.add_argument("--doc", help="按发文字号增量重建单文件")
    ap.add_argument("--data-dir", default="data", help="数据目录")
    args = ap.parse_args()

    asyncio.run(run_ingest(args))


if __name__ == "__main__":
    main()
