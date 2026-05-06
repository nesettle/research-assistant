"""
网络搜索模块
使用 DuckDuckGo 搜索学术信息，作为本地论文库的补充数据源
"""
from typing import List, Dict

from duckduckgo_search import DDGS


def web_search(
    query: str,
    max_results: int = 8,
    search_type: str = "general",
) -> List[Dict]:
    """
    使用 DuckDuckGo 搜索网络信息

    Args:
        query: 搜索关键词
        max_results: 最大返回结果数
        search_type: 搜索类型
            - "general": 通用搜索
            - "academic": 学术搜索（自动添加学术关键词）

    Returns:
        [{"title": "...", "url": "...", "snippet": "..."}, ...]
    """
    # 学术搜索模式：添加学术关键词
    if search_type == "academic":
        query = _make_academic_query(query)

    results = []

    try:
        with DDGS() as ddgs:
            search_results = ddgs.text(
                keywords=query,
                max_results=max_results,
                region="cn-zh",      # 中文区域
            )

            for r in search_results:
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                })

    except Exception as e:
        results.append({
            "title": "搜索出错",
            "url": "",
            "snippet": f"DuckDuckGo 搜索失败: {str(e)}",
        })

    return results


def scholar_search(query: str, max_results: int = 5) -> List[Dict]:
    """
    专门针对学术文献的搜索
    通过在 DuckDuckGo 中搜索 Google Scholar / arXiv 等学术站点

    Args:
        query: 搜索关键词
        max_results: 最大返回结果数

    Returns:
        [{"title": "...", "url": "...", "snippet": "..."}, ...]
    """
    # 限定学术站点
    academic_query = f"{query} site:scholar.google.com OR site:arxiv.org OR site:doi.org OR site:researchgate.net"

    return web_search(academic_query, max_results=max_results)


def _make_academic_query(query: str) -> str:
    """将普通查询转为学术查询"""
    # 如果已经包含英文学术关键词，不做修改
    academic_keywords = ["paper", "research", "journal", "arxiv", "doi", "scholar"]
    if any(kw in query.lower() for kw in academic_keywords):
        return query

    return f"{query} research paper"


def format_search_results(results: List[Dict]) -> str:
    """
    将搜索结果格式化为可读文本（用于 LLM prompt 注入）

    Args:
        results: web_search 返回的结果列表

    Returns:
        格式化的文本字符串
    """
    if not results:
        return "未找到相关网络搜索结果。"

    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"[{i}] {r['title']}\n"
            f"    链接: {r['url']}\n"
            f"    摘要: {r['snippet']}"
        )

    return "\n\n".join(parts)
