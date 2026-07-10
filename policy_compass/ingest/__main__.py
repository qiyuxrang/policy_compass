"""ingest CLI：--all 全量重建；--doc <发文字号> 单文件增量。
流程：加载元数据 → supersedes 回写并落盘 → 解析 → 切块 → 向量化 → 写索引。"""

import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    # 注意：import 放在 load_dotenv 之后，确保配置读到 .env
    from policy_compass.ingest.chunker import make_chunks
    from policy_compass.ingest.indexer import get_milvus, upsert_doc
    from policy_compass.ingest.metadata import apply_supersedes, load_metadata, save_metadata
    from policy_compass.ingest.parser import read_text
    from policy_compass.retrieval.embedder import embed_texts

    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true", help="全量重建")
    g.add_argument("--doc", help="按发文字号增量重建单文件")
    ap.add_argument("--data-dir", default="data", help="数据目录")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    rows = apply_supersedes(load_metadata(data_dir / "metadata.csv"))
    save_metadata(rows, data_dir / "metadata.csv")  # 回写结果落盘（superseded_by/废止）

    targets = rows if args.all else [r for r in rows if r.doc_no == args.doc]
    if not targets:
        raise SystemExit(f"未找到文件: {args.doc}")

    client = get_milvus()
    for meta in targets:
        text = read_text(data_dir / meta.file)
        chunks = make_chunks(text, meta)
        vectors = asyncio.run(embed_texts([c.text for c in chunks]))
        n = upsert_doc(client, meta.doc_no, chunks, vectors)
        print(f"[ingest] {meta.doc_no} -> {n} chunks")


if __name__ == "__main__":
    main()
