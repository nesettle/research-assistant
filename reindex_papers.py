import os
import sys
import time

import config
from modules.paper_processor import process_paper, get_paper_list
from modules.vector_store import VectorStore


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    vs = VectorStore()
    stats = vs.get_stats()
    indexed = set(stats.get("paper_files", []))
    pdfs = [p["file_name"] for p in get_paper_list()]
    pending = [p for p in pdfs if p not in indexed]

    print(f"当前文件夹 PDF: {len(pdfs)} 篇")
    print(f"已索引: {len(indexed)} 篇, {stats['total_chunks']} 个文本块")
    print(f"待索引: {len(pending)} 篇")

    start_all = time.time()
    failed = []

    for i, pdf in enumerate(pending, 1):
        start = time.time()
        path = os.path.join(config.PAPERS_DIR, pdf)
        print(f"[{i}/{len(pending)}] 开始: {pdf}", flush=True)
        try:
            chunks = process_paper(path)
            print(f"[{i}/{len(pending)}] 文本块: {len(chunks)}", flush=True)
            added = vs.add_documents(chunks)
            elapsed = time.time() - start
            print(f"[{i}/{len(pending)}] 完成: {pdf} -> {added} 块, 用时 {elapsed:.1f}s", flush=True)
        except Exception as e:
            failed.append((pdf, str(e)))
            print(f"[{i}/{len(pending)}] 失败: {pdf} -> {e}", flush=True)

    final_stats = vs.get_stats()
    print("全部完成", flush=True)
    print(f"总用时: {time.time() - start_all:.1f}s", flush=True)
    print(f"最终: {final_stats['total_papers']} 篇, {final_stats['total_chunks']} 个文本块", flush=True)
    print(f"失败: {len(failed)} 篇", flush=True)
    for pdf, err in failed:
        print(f"FAILED: {pdf} -> {err}", flush=True)


if __name__ == "__main__":
    main()
