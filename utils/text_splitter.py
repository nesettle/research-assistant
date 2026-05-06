"""
文本分块工具
将长文本智能切分为适合向量化的小块，保留上下文连贯性
"""
import re
from typing import List, Dict


def split_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 200,
    metadata: dict = None,
) -> List[Dict]:
    """
    将文本按段落感知的方式切分为小块

    Args:
        text: 待切分的文本
        chunk_size: 每块最大字符数
        chunk_overlap: 相邻块的重叠字符数
        metadata: 附加到每个块的元信息（如论文标题、页码等）

    Returns:
        列表，每个元素是 {"text": "...", "metadata": {...}}
    """
    if not text or not text.strip():
        return []

    if metadata is None:
        metadata = {}

    # 清理文本：合并多余空行，但保留段落结构
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = text.strip()

    # 按优先级尝试不同的分割符
    separators = [
        "\n\n",    # 段落分隔（最优先）
        "\n",      # 行分隔
        "。",      # 中文句号
        ". ",      # 英文句号
        "；",      # 中文分号
        "; ",      # 英文分号
        "，",      # 中文逗号
        ", ",      # 英文逗号
        " ",       # 空格
    ]

    chunks = _recursive_split(text, separators, chunk_size)

    # 添加重叠部分，保证上下文连贯
    chunks_with_overlap = _add_overlap(chunks, chunk_overlap)

    # 包装为带 metadata 的字典
    result = []
    for i, chunk_text in enumerate(chunks_with_overlap):
        chunk_text = chunk_text.strip()
        if not chunk_text:
            continue
        chunk_meta = {
            **metadata,
            "chunk_index": i,
            "chunk_total": len(chunks_with_overlap),
        }
        result.append({
            "text": chunk_text,
            "metadata": chunk_meta,
        })

    return result


def _recursive_split(text: str, separators: list, chunk_size: int) -> List[str]:
    """递归地用不同分隔符切分文本，确保每块不超过 chunk_size"""
    if len(text) <= chunk_size:
        return [text]

    # 找到能用的分隔符
    separator = None
    for sep in separators:
        if sep in text:
            separator = sep
            break

    if separator is None:
        # 没有合适的分隔符，直接硬切
        return _hard_split(text, chunk_size)

    # 用分隔符切分
    parts = text.split(separator)
    chunks = []
    current_chunk = ""

    for part in parts:
        test_chunk = current_chunk + separator + part if current_chunk else part

        if len(test_chunk) <= chunk_size:
            current_chunk = test_chunk
        else:
            if current_chunk:
                chunks.append(current_chunk)

            if len(part) > chunk_size:
                # 这一部分本身就超长，用下一级分隔符继续切
                remaining_separators = separators[separators.index(separator) + 1:]
                sub_chunks = _recursive_split(part, remaining_separators, chunk_size)
                chunks.extend(sub_chunks)
                current_chunk = ""
            else:
                current_chunk = part

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def _hard_split(text: str, chunk_size: int) -> List[str]:
    """当没有合适分隔符时，按固定大小硬切"""
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])
    return chunks


def _add_overlap(chunks: List[str], overlap: int) -> List[str]:
    """在相邻文本块之间添加重叠部分"""
    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    result = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_chunk = chunks[i - 1]
        # 从上一个块的末尾取 overlap 个字符作为当前块的前缀
        overlap_text = prev_chunk[-overlap:] if len(prev_chunk) > overlap else prev_chunk
        result.append(overlap_text + chunks[i])

    return result
