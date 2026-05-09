"""
PDF 论文处理模块
负责解析 PDF 文件，提取文本和元信息，并进行智能分块
"""
import os
import re
from typing import List, Dict, Optional
from datetime import datetime

import fitz  # PyMuPDF

from utils.text_splitter import split_text
import config


def extract_text_from_pdf(pdf_path: str) -> Dict:
    """
    从 PDF 文件中提取文本和元信息

    Args:
        pdf_path: PDF 文件路径

    Returns:
        {
            "metadata": {"title": ..., "author": ..., "pages": ..., ...},
            "pages": [{"page_num": 1, "text": "..."}, ...],
            "full_text": "完整文本"
        }
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"文件不存在: {pdf_path}")

    doc = fitz.open(pdf_path)

    # 提取元信息
    meta = doc.metadata or {}
    metadata = {
        "title": meta.get("title", "").strip() or _guess_title(doc),
        "author": meta.get("author", "").strip() or "未知作者",
        "subject": meta.get("subject", "").strip(),
        "keywords": meta.get("keywords", "").strip(),
        "pages": doc.page_count,
        "file_name": os.path.basename(pdf_path),
        "file_path": pdf_path,
        "import_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 逐页提取文本
    pages = []
    full_text_parts = []

    for page_num in range(doc.page_count):
        page = doc[page_num]
        text = page.get_text("text")

        # 清理文本
        text = _clean_text(text)

        if text.strip():
            pages.append({
                "page_num": page_num + 1,
                "text": text,
            })
            full_text_parts.append(text)

    doc.close()

    return {
        "metadata": metadata,
        "pages": pages,
        "full_text": "\n\n".join(full_text_parts),
    }


def process_paper(pdf_path: str) -> List[Dict]:
    """
    处理单篇论文：解析 PDF → 全文统一分块 → 返回带元信息的文本块

    Args:
        pdf_path: PDF 文件路径

    Returns:
        文本块列表 [{"text": "...", "metadata": {...}}, ...]
    """
    result = extract_text_from_pdf(pdf_path)
    metadata = result["metadata"]
    pages = result["pages"]

    if not pages:
        return []

    # 拼接全文，记录每页文本在全文中的起止位置
    full_text = ""
    page_spans = []  # [(start, end, page_num), ...]
    for page_info in pages:
        start = len(full_text)
        full_text += page_info["text"] + "\n\n"
        end = len(full_text)
        page_spans.append((start, end, page_info["page_num"]))

    # 对全文统一分块
    raw_chunks = split_text(
        text=full_text,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        metadata={**metadata, "source_type": "local_paper"},
    )

    # 为每个 chunk 反查页码
    offset = 0
    for chunk in raw_chunks:
        chunk_start = full_text.find(chunk["text"][:80], offset)
        if chunk_start < 0:
            chunk_start = offset
        chunk_end = chunk_start + len(chunk["text"])
        offset = chunk_start

        chunk_pages = []
        for span_start, span_end, page_num in page_spans:
            if chunk_start < span_end and chunk_end > span_start:
                chunk_pages.append(page_num)

        if chunk_pages:
            if len(chunk_pages) == 1:
                chunk["metadata"]["page_num"] = chunk_pages[0]
            else:
                chunk["metadata"]["page_num"] = f"{chunk_pages[0]}-{chunk_pages[-1]}"
        else:
            chunk["metadata"]["page_num"] = "?"

    return raw_chunks


def process_papers_directory(directory: str = None) -> Dict[str, List[Dict]]:
    """
    批量处理目录下的所有 PDF 论文

    Args:
        directory: PDF 文件目录，默认使用 config.PAPERS_DIR

    Returns:
        {文件名: [文本块列表], ...}
    """
    if directory is None:
        directory = config.PAPERS_DIR

    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
        return {}

    results = {}
    pdf_files = [f for f in os.listdir(directory) if f.lower().endswith(".pdf")]

    for pdf_file in pdf_files:
        pdf_path = os.path.join(directory, pdf_file)
        try:
            chunks = process_paper(pdf_path)
            results[pdf_file] = chunks
            print(f"  ✅ {pdf_file}: {len(chunks)} 个文本块")
        except Exception as e:
            print(f"  ❌ {pdf_file}: 处理失败 - {e}")
            results[pdf_file] = []

    return results


def get_paper_list(directory: str = None) -> List[Dict]:
    """
    获取论文目录中所有 PDF 的基本信息

    Returns:
        [{"file_name": ..., "title": ..., "pages": ..., "size_mb": ...}, ...]
    """
    if directory is None:
        directory = config.PAPERS_DIR

    if not os.path.exists(directory):
        return []

    papers = []
    pdf_files = [f for f in os.listdir(directory) if f.lower().endswith(".pdf")]

    for pdf_file in pdf_files:
        pdf_path = os.path.join(directory, pdf_file)
        try:
            doc = fitz.open(pdf_path)
            meta = doc.metadata or {}
            papers.append({
                "file_name": pdf_file,
                "title": meta.get("title", "").strip() or pdf_file,
                "author": meta.get("author", "").strip() or "未知",
                "pages": doc.page_count,
                "size_mb": round(os.path.getsize(pdf_path) / 1024 / 1024, 2),
            })
            doc.close()
        except Exception:
            papers.append({
                "file_name": pdf_file,
                "title": pdf_file,
                "author": "无法读取",
                "pages": 0,
                "size_mb": round(os.path.getsize(pdf_path) / 1024 / 1024, 2),
            })

    return papers


def _guess_title(doc) -> str:
    """当 PDF 元信息没有标题时，尝试从第一页提取标题"""
    if doc.page_count == 0:
        return "未知标题"

    first_page = doc[0]
    text = first_page.get_text("text")
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    if lines:
        # 取第一页前几个非空行中最长的作为标题猜测
        candidates = lines[:5]
        if candidates:
            title = max(candidates, key=len)
            # 限制长度
            if len(title) > 200:
                title = title[:200]
            return title

    return "未知标题"


def _clean_text(text: str) -> str:
    """清理 PDF 提取的文本"""
    # 移除多余空白但保留段落结构
    text = re.sub(r'[ \t]+', ' ', text)
    # 移除页眉页脚常见模式（页码等）
    text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
    # 合并被断行打断的单词（英文连字符断行）
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
    return text
