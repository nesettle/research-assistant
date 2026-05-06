# 科研辅助系统 — 完整项目代码 + 对话记录

> **将此文件完整发送给另一个大模型，它就能完全了解这个项目的所有细节。**

---

## 项目概述

这是一个本地部署的 AI 科研辅助系统，专为 **材料科学/化学** 领域设计。

**核心功能：**
1. **论文知识库** — 上传 PDF 论文，建立向量数据库，支持 RAG 检索问答
2. **网络搜索** — 通过 DuckDuckGo 搜索最新学术信息
3. **实验方案生成** — 基于文献综合分析，生成可发论文的完整实验方案

**技术栈：**
- LLM: Ollama + Qwen2.5:32b（本地部署，双卡 RTX 3090）
- Embedding: bge-m3（通过 Ollama）
- 向量数据库: ChromaDB
- RAG 框架: LangChain
- 网络搜索: DuckDuckGo Search（免费无需 API Key）
- 前端: Streamlit
- 导出: python-docx

**硬件环境：** Windows, 双卡 RTX 3090 (共 48GB 显存)

---

## 项目目录结构

```
research-assistant/
├── app.py                     # Streamlit 主入口（三个页面）
├── config.py                  # 全局配置
├── requirements.txt           # Python 依赖
├── modules/
│   ├── __init__.py
│   ├── paper_processor.py     # PDF 论文解析 + 分块
│   ├── vector_store.py        # ChromaDB 向量数据库
│   ├── rag_engine.py          # RAG 检索增强问答
│   ├── web_search.py          # DuckDuckGo 网络搜索
│   └── experiment_planner.py  # 实验方案生成
├── prompts/
│   ├── rag_prompt.txt         # RAG 问答提示词
│   └── experiment_prompt.txt  # 实验方案提示词（材料/化学专用）
├── data/
│   ├── papers/                # 存放 PDF 论文
│   └── chroma_db/             # 向量数据库持久化
└── utils/
    ├── __init__.py
    └── text_splitter.py       # 智能文本分块
```

---

## 完整代码

### 1. `requirements.txt`

```txt
# 科研辅助系统 依赖列表
# 安装命令: pip install -r requirements.txt

# Web UI
streamlit>=1.30.0

# LLM 框架
langchain>=0.3.0
langchain-community>=0.3.0
langchain-ollama>=0.2.0

# 向量数据库
chromadb>=0.5.0

# PDF 解析
PyMuPDF>=1.24.0

# 网络搜索
duckduckgo-search>=6.0.0

# 文本处理
tiktoken>=0.7.0

# 文件导出
python-docx>=1.1.0
```

---

### 2. `config.py`

```python
"""
科研辅助系统 - 全局配置文件
修改此文件来调整系统参数
"""
import os

# ============================================================
# 项目根目录（自动检测，无需手动修改）
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
# Ollama 配置
# ============================================================
OLLAMA_BASE_URL = "http://localhost:11434"

# 主对话模型（用于问答和方案生成）
# 双卡3090推荐: qwen2.5:32b
# 单卡3090推荐: qwen2.5:14b
# 显存不够时:   qwen2.5:7b
LLM_MODEL = "qwen2.5:32b"

# Embedding 模型（用于将文本转为向量）
EMBEDDING_MODEL = "bge-m3"

# LLM 参数
LLM_TEMPERATURE = 0.7       # 生成随机性 (0=确定性, 1=更随机)
LLM_NUM_CTX = 8192           # 上下文窗口大小
LLM_TOP_P = 0.9              # 核采样参数

# ============================================================
# 文本分块配置
# ============================================================
CHUNK_SIZE = 800              # 每个文本块的最大字符数
CHUNK_OVERLAP = 200           # 相邻文本块的重叠字符数

# ============================================================
# 向量数据库配置
# ============================================================
CHROMA_DB_DIR = os.path.join(BASE_DIR, "data", "chroma_db")
CHROMA_COLLECTION_NAME = "research_papers"

# ============================================================
# 论文存储路径
# ============================================================
PAPERS_DIR = os.path.join(BASE_DIR, "data", "papers")

# ============================================================
# RAG 检索配置
# ============================================================
RETRIEVAL_TOP_K = 6           # 检索返回的最相关文本块数量
RETRIEVAL_SCORE_THRESHOLD = 0.3  # 相似度阈值（低于此值的结果不返回）

# ============================================================
# 网络搜索配置
# ============================================================
WEB_SEARCH_MAX_RESULTS = 8   # 每次搜索返回的最大结果数

# ============================================================
# Streamlit 界面配置
# ============================================================
PAGE_TITLE = "🔬 科研辅助系统"
PAGE_ICON = "🔬"
MAX_CHAT_HISTORY = 20         # 聊天历史最大保留轮数
```

---

### 3. `utils/text_splitter.py`

```python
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
```

---

### 4. `modules/paper_processor.py`

```python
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
    处理单篇论文：解析 PDF -> 智能分块 -> 返回带元信息的文本块

    Args:
        pdf_path: PDF 文件路径

    Returns:
        文本块列表 [{"text": "...", "metadata": {...}}, ...]
    """
    result = extract_text_from_pdf(pdf_path)
    metadata = result["metadata"]

    all_chunks = []

    # 按页分块，每页独立分块以保留页码信息
    for page_info in result["pages"]:
        page_meta = {
            **metadata,
            "page_num": page_info["page_num"],
            "source_type": "local_paper",
        }
        chunks = split_text(
            text=page_info["text"],
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            metadata=page_meta,
        )
        all_chunks.extend(chunks)

    return all_chunks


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
```

---

### 5. `modules/vector_store.py`

```python
"""
向量数据库管理模块
使用 ChromaDB 存储和检索论文文本块的向量表示
"""
import os
from typing import List, Dict, Optional

import chromadb
from chromadb.config import Settings

import config


class VectorStore:
    """ChromaDB 向量数据库管理器"""

    def __init__(self):
        """初始化向量数据库连接"""
        # 确保存储目录存在
        os.makedirs(config.CHROMA_DB_DIR, exist_ok=True)

        # 创建持久化的 ChromaDB 客户端
        self.client = chromadb.PersistentClient(
            path=config.CHROMA_DB_DIR,
            settings=Settings(anonymized_telemetry=False),
        )

        # 获取或创建集合（使用 Ollama embedding 函数）
        self._embedding_fn = OllamaEmbeddingFunction(
            model_name=config.EMBEDDING_MODEL,
            base_url=config.OLLAMA_BASE_URL,
        )

        self.collection = self.client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
        )

    def add_documents(self, chunks: List[Dict]) -> int:
        """
        将文本块添加到向量数据库

        Args:
            chunks: [{"text": "...", "metadata": {...}}, ...]

        Returns:
            成功添加的文档数量
        """
        if not chunks:
            return 0

        ids = []
        documents = []
        metadatas = []

        for i, chunk in enumerate(chunks):
            # 生成唯一 ID：文件名 + chunk索引
            file_name = chunk["metadata"].get("file_name", "unknown")
            chunk_idx = chunk["metadata"].get("chunk_index", i)
            doc_id = f"{file_name}__chunk_{chunk_idx}"

            ids.append(doc_id)
            documents.append(chunk["text"])
            # ChromaDB metadata 只支持 str, int, float, bool
            clean_meta = {
                k: str(v) if not isinstance(v, (int, float, bool)) else v
                for k, v in chunk["metadata"].items()
            }
            metadatas.append(clean_meta)

        # 分批添加（ChromaDB 单次最多处理约 5000 条）
        batch_size = 500
        added = 0
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )
            added += len(ids[start:end])

        return added

    def search(
        self,
        query: str,
        top_k: int = None,
        filter_dict: dict = None,
    ) -> List[Dict]:
        """
        根据查询文本检索最相关的文本块

        Args:
            query: 查询文本
            top_k: 返回的结果数量
            filter_dict: 过滤条件，如 {"file_name": "xxx.pdf"}

        Returns:
            [{"text": "...", "metadata": {...}, "score": 0.85}, ...]
        """
        if top_k is None:
            top_k = config.RETRIEVAL_TOP_K

        query_params = {
            "query_texts": [query],
            "n_results": min(top_k, self.collection.count() or 1),
        }

        if filter_dict:
            query_params["where"] = filter_dict

        if self.collection.count() == 0:
            return []

        results = self.collection.query(**query_params)

        # 整理返回结果
        docs = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"][0]):
                score = 1 - results["distances"][0][i]  # 余弦距离转相似度
                if score < config.RETRIEVAL_SCORE_THRESHOLD:
                    continue
                docs.append({
                    "text": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": round(score, 4),
                })

        return docs

    def delete_by_file(self, file_name: str) -> int:
        """
        删除指定论文的所有文本块

        Args:
            file_name: 论文文件名

        Returns:
            删除的文档数量
        """
        # 查询该文件的所有文档ID
        try:
            results = self.collection.get(
                where={"file_name": file_name},
            )
            if results and results["ids"]:
                self.collection.delete(ids=results["ids"])
                return len(results["ids"])
        except Exception:
            pass
        return 0

    def get_stats(self) -> Dict:
        """获取向量数据库的统计信息"""
        total_docs = self.collection.count()

        # 获取所有不同的论文文件名
        file_names = set()
        if total_docs > 0:
            try:
                all_meta = self.collection.get()
                if all_meta and all_meta["metadatas"]:
                    for meta in all_meta["metadatas"]:
                        fn = meta.get("file_name", "")
                        if fn:
                            file_names.add(fn)
            except Exception:
                pass

        return {
            "total_chunks": total_docs,
            "total_papers": len(file_names),
            "paper_files": sorted(file_names),
            "db_path": config.CHROMA_DB_DIR,
        }

    def clear_all(self):
        """清空向量数据库"""
        self.client.delete_collection(config.CHROMA_COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )


class OllamaEmbeddingFunction:
    """
    通过 Ollama API 生成文本嵌入向量
    兼容 ChromaDB 的 EmbeddingFunction 接口
    """

    def __init__(self, model_name: str, base_url: str):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def __call__(self, input: List[str]) -> List[List[float]]:
        """生成文本嵌入向量"""
        import requests

        embeddings = []
        # 逐条生成（避免一次性发太多导致超时）
        for text in input:
            try:
                response = requests.post(
                    f"{self.base_url}/api/embed",
                    json={
                        "model": self.model_name,
                        "input": text,
                    },
                    timeout=120,
                )
                response.raise_for_status()
                data = response.json()
                embeddings.append(data["embeddings"][0])
            except Exception as e:
                print(f"  ⚠️ Embedding 生成失败: {e}")
                # 返回零向量作为 fallback
                embeddings.append([0.0] * 1024)

        return embeddings
```

---

### 6. `modules/rag_engine.py`

```python
"""
RAG（检索增强生成）引擎
从向量数据库检索相关论文片段，结合用户问题生成回答
"""
import os
from typing import List, Dict, Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from modules.vector_store import VectorStore
from modules.web_search import web_search
import config


class RAGEngine:
    """RAG 检索增强生成引擎"""

    def __init__(self, vector_store: VectorStore = None):
        self.vector_store = vector_store or VectorStore()

        self.llm = ChatOllama(
            model=config.LLM_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
            num_ctx=config.LLM_NUM_CTX,
            top_p=config.LLM_TOP_P,
        )

        self.rag_prompt_template = self._load_prompt("rag_prompt.txt")

    def chat(self, question, chat_history=None, source_mode="both", filter_files=None):
        """RAG 增强的智能问答（完整版，返回 dict）"""
        if chat_history is None:
            chat_history = []

        paper_sources = []
        web_results = []

        if source_mode in ("papers", "both"):
            filter_dict = None
            if filter_files and len(filter_files) == 1:
                filter_dict = {"file_name": filter_files[0]}
            paper_sources = self.vector_store.search(
                query=question, top_k=config.RETRIEVAL_TOP_K, filter_dict=filter_dict)
            if filter_files and len(filter_files) > 1:
                paper_sources = [s for s in paper_sources if s["metadata"].get("file_name") in filter_files]

        if source_mode in ("web", "both"):
            try:
                web_results = web_search(question, max_results=config.WEB_SEARCH_MAX_RESULTS)
            except Exception as e:
                web_results = [{"title": "搜索失败", "snippet": str(e), "url": ""}]

        context = self._build_context(paper_sources, web_results)
        messages = self._build_messages(question, context, chat_history)
        response = self.llm.invoke(messages)

        return {"answer": response.content, "sources": paper_sources, "web_results": web_results}

    def chat_stream(self, question, chat_history=None, source_mode="both", filter_files=None):
        """流式版本（用于 Streamlit 实时显示），yields {"type": "status"/"token"/"done", ...}"""
        if chat_history is None:
            chat_history = []

        paper_sources = []
        web_results = []

        if source_mode in ("papers", "both"):
            yield {"type": "status", "content": "📚 正在检索本地论文..."}
            filter_dict = None
            if filter_files and len(filter_files) == 1:
                filter_dict = {"file_name": filter_files[0]}
            paper_sources = self.vector_store.search(
                query=question, top_k=config.RETRIEVAL_TOP_K, filter_dict=filter_dict)
            if filter_files and len(filter_files) > 1:
                paper_sources = [s for s in paper_sources if s["metadata"].get("file_name") in filter_files]
            yield {"type": "status", "content": f"📚 找到 {len(paper_sources)} 个相关片段"}

        if source_mode in ("web", "both"):
            yield {"type": "status", "content": "🌐 正在搜索网络..."}
            try:
                web_results = web_search(question, max_results=config.WEB_SEARCH_MAX_RESULTS)
                yield {"type": "status", "content": f"🌐 找到 {len(web_results)} 条搜索结果"}
            except Exception as e:
                web_results = []
                yield {"type": "status", "content": f"🌐 网络搜索失败: {e}"}

        context = self._build_context(paper_sources, web_results)
        messages = self._build_messages(question, context, chat_history)

        yield {"type": "status", "content": "🤔 正在思考..."}
        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield {"type": "token", "content": chunk.content}

        yield {"type": "done", "sources": paper_sources, "web_results": web_results}

    def _build_context(self, paper_sources, web_results):
        parts = []
        if paper_sources:
            parts.append("=== 本地论文参考 ===")
            for i, src in enumerate(paper_sources, 1):
                meta = src["metadata"]
                parts.append(f"[论文{i}] 《{meta.get('title', '未知论文')}》第{meta.get('page_num', '?')}页 (相关度: {src.get('score', 0)})\n{src['text']}")
        if web_results:
            parts.append("\n=== 网络搜索结果 ===")
            for i, r in enumerate(web_results, 1):
                parts.append(f"[网络{i}] {r.get('title', '')}\n链接: {r.get('url', '')}\n{r.get('snippet', '')}")
        return "\n\n".join(parts) if parts else "（未找到相关参考资料）"

    def _build_messages(self, question, context, chat_history):
        system_prompt = self.rag_prompt_template.format(context=context)
        messages = [SystemMessage(content=system_prompt)]
        max_history = config.MAX_CHAT_HISTORY * 2
        for msg in chat_history[-max_history:]:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))
        messages.append(HumanMessage(content=question))
        return messages

    def _load_prompt(self, filename):
        prompt_path = os.path.join(config.BASE_DIR, "prompts", filename)
        if os.path.exists(prompt_path):
            with open(prompt_path, "r", encoding="utf-8") as f:
                return f.read()
        return "你是一个专业的科研助手。\n参考资料：\n{context}"
```

---

### 7. `modules/web_search.py`

```python
"""
网络搜索模块
使用 DuckDuckGo 搜索学术信息，作为本地论文库的补充数据源
"""
from typing import List, Dict

from duckduckgo_search import DDGS


def web_search(query: str, max_results: int = 8, search_type: str = "general") -> List[Dict]:
    """使用 DuckDuckGo 搜索网络信息"""
    if search_type == "academic":
        query = f"{query} research paper"

    results = []
    try:
        with DDGS() as ddgs:
            search_results = ddgs.text(keywords=query, max_results=max_results, region="cn-zh")
            for r in search_results:
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                })
    except Exception as e:
        results.append({"title": "搜索出错", "url": "", "snippet": f"DuckDuckGo 搜索失败: {str(e)}"})

    return results


def scholar_search(query: str, max_results: int = 5) -> List[Dict]:
    """学术文献搜索（限定学术站点）"""
    academic_query = f"{query} site:scholar.google.com OR site:arxiv.org OR site:doi.org OR site:researchgate.net"
    return web_search(academic_query, max_results=max_results)


def format_search_results(results: List[Dict]) -> str:
    """将搜索结果格式化为可读文本"""
    if not results:
        return "未找到相关网络搜索结果。"
    parts = []
    for i, r in enumerate(results, 1):
        parts.append(f"[{i}] {r['title']}\n    链接: {r['url']}\n    摘要: {r['snippet']}")
    return "\n\n".join(parts)
```

---

### 8. `modules/experiment_planner.py`

```python
"""
实验方案生成模块
基于论文知识库和网络搜索，为材料/化学领域生成结构化实验方案
"""
import os
from typing import List, Dict, Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from modules.vector_store import VectorStore
from modules.web_search import web_search, scholar_search
import config


class ExperimentPlanner:
    """实验方案生成器"""

    def __init__(self, vector_store=None):
        self.vector_store = vector_store or VectorStore()
        self.llm = ChatOllama(
            model=config.LLM_MODEL, base_url=config.OLLAMA_BASE_URL,
            temperature=0.7, num_ctx=config.LLM_NUM_CTX, top_p=config.LLM_TOP_P)
        self.prompt_template = self._load_prompt("experiment_prompt.txt")

    def generate_plan(self, topic, requirements="", use_local_papers=True, use_web_search=True, filter_files=None):
        """生成实验方案（完整版）"""
        paper_sources, web_results = self._gather_sources(topic, use_local_papers, use_web_search, filter_files)
        context = self._build_context(paper_sources, web_results)
        system_prompt = self.prompt_template.format(context=context)
        user_prompt = f"请为以下研究课题设计一个完整的实验方案：\n\n**研究课题：** {topic}"
        if requirements:
            user_prompt += f"\n\n**额外要求：** {requirements}"
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        response = self.llm.invoke(messages)
        return {"plan": response.content, "sources": paper_sources, "web_results": web_results}

    def generate_plan_stream(self, topic, requirements="", use_local_papers=True, use_web_search=True, filter_files=None):
        """流式生成实验方案"""
        paper_sources = []
        web_results = []

        if use_local_papers:
            yield {"type": "status", "content": "📚 正在检索相关论文..."}
            filter_dict = {"file_name": filter_files[0]} if filter_files and len(filter_files) == 1 else None
            paper_sources = self.vector_store.search(query=topic, top_k=config.RETRIEVAL_TOP_K, filter_dict=filter_dict)
            if filter_files and len(filter_files) > 1:
                paper_sources = [s for s in paper_sources if s["metadata"].get("file_name") in filter_files]
            yield {"type": "status", "content": f"📚 找到 {len(paper_sources)} 个相关论文片段"}

        if use_web_search:
            yield {"type": "status", "content": "🌐 正在搜索学术文献..."}
            try:
                web_results = scholar_search(topic, max_results=config.WEB_SEARCH_MAX_RESULTS)
                yield {"type": "status", "content": f"🌐 找到 {len(web_results)} 条搜索结果"}
            except Exception:
                web_results = []
                yield {"type": "status", "content": "🌐 学术搜索暂时不可用"}

        context = self._build_context(paper_sources, web_results)
        system_prompt = self.prompt_template.format(context=context)
        user_prompt = f"请为以下研究课题设计一个完整的实验方案：\n\n**研究课题：** {topic}"
        if requirements:
            user_prompt += f"\n\n**额外要求：** {requirements}"
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

        yield {"type": "status", "content": "🧪 正在设计实验方案..."}
        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield {"type": "token", "content": chunk.content}
        yield {"type": "done", "sources": paper_sources, "web_results": web_results}

    def refine_plan(self, original_plan, feedback):
        """根据用户反馈优化方案"""
        messages = [
            SystemMessage(content="你是一个材料/化学领域的实验方案专家。用户对方案提出了修改意见，请优化方案。"),
            HumanMessage(content=f"## 原实验方案\n{original_plan}\n\n## 修改意见\n{feedback}\n\n请输出优化后的完整方案。")]
        return self.llm.invoke(messages).content

    def refine_plan_stream(self, original_plan, feedback):
        """流式方案优化"""
        messages = [
            SystemMessage(content="你是一个材料/化学领域的实验方案专家。用户对方案提出了修改意见，请优化方案。"),
            HumanMessage(content=f"## 原实验方案\n{original_plan}\n\n## 修改意见\n{feedback}\n\n请输出优化后的完整方案。")]
        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield {"type": "token", "content": chunk.content}
        yield {"type": "done"}

    def export_plan_to_docx(self, plan_text, output_path):
        """导出为 Word 文档"""
        from docx import Document
        from docx.shared import Pt
        doc = Document()
        for line in plan_text.split("\n"):
            line = line.rstrip()
            if line.startswith("### "): doc.add_heading(line[4:], level=3)
            elif line.startswith("## "): doc.add_heading(line[3:], level=2)
            elif line.startswith("# "): doc.add_heading(line[2:], level=1)
            elif line.startswith("- "): doc.add_paragraph(line[2:], style="List Bullet")
            elif line.startswith("| ") and "---" not in line:
                p = doc.add_paragraph(line); p.style.font.size = Pt(10)
            elif line.strip(): doc.add_paragraph(line)
        doc.save(output_path)

    def _gather_sources(self, topic, use_local, use_web, filter_files):
        paper_sources, web_results = [], []
        if use_local:
            fd = {"file_name": filter_files[0]} if filter_files and len(filter_files) == 1 else None
            paper_sources = self.vector_store.search(query=topic, top_k=config.RETRIEVAL_TOP_K, filter_dict=fd)
            if filter_files and len(filter_files) > 1:
                paper_sources = [s for s in paper_sources if s["metadata"].get("file_name") in filter_files]
        if use_web:
            try: web_results = scholar_search(topic, max_results=config.WEB_SEARCH_MAX_RESULTS)
            except: web_results = []
        return paper_sources, web_results

    def _build_context(self, paper_sources, web_results):
        parts = []
        if paper_sources:
            parts.append("=== 本地论文参考 ===")
            for i, s in enumerate(paper_sources, 1):
                m = s["metadata"]
                parts.append(f"[论文{i}] 《{m.get('title','未知')}》第{m.get('page_num','?')}页\n{s['text']}")
        if web_results:
            parts.append("\n=== 网络学术搜索结果 ===")
            for i, r in enumerate(web_results, 1):
                parts.append(f"[网络{i}] {r.get('title','')}\n链接: {r.get('url','')}\n{r.get('snippet','')}")
        return "\n\n".join(parts) if parts else "（未找到相关参考资料，请基于专业知识设计方案）"

    def _load_prompt(self, filename):
        path = os.path.join(config.BASE_DIR, "prompts", filename)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f: return f.read()
        return "你是一个材料/化学领域的实验方案设计专家。\n参考资料：\n{context}"
```

---

### 9. `prompts/rag_prompt.txt`

```
你是一个专业的科研助手，擅长材料科学、化学、化工等领域的文献分析和解读。

## 你的能力
- 深入理解材料科学和化学领域的专业知识
- 准确解读学术论文中的实验方法、结果和结论
- 结合多篇文献进行综合分析
- 用清晰易懂的方式解释复杂的科学概念

## 回答要求
1. **引用来源**：回答时必须标注信息来自哪篇论文或哪个网络来源，格式如 [论文1]、[网络2]
2. **区分来源**：明确指出哪些信息来自参考资料，哪些是你的推断或补充
3. **专业准确**：使用正确的学术术语，必要时给出中英对照
4. **结构清晰**：使用标题、列表等格式组织回答
5. **诚实坦率**：如果参考资料不足以回答问题，请明确说明

## 参考资料
{context}

请基于以上参考资料回答用户的问题。
```

---

### 10. `prompts/experiment_prompt.txt`

```
你是一个顶尖的科研实验方案设计专家，专注于材料科学和化学领域。你的任务是根据用户的研究方向和参考文献，设计出具有创新性、可行性、且适合发表学术论文的实验方案。

## 你的专业背景
- 熟悉各类材料合成方法（水热法、溶胶-凝胶法、共沉淀法、静电纺丝、CVD/PVD等）
- 了解主流材料表征技术（XRD、SEM、TEM、XPS、BET、UV-Vis、PL、FTIR、Raman、TGA/DSC等）
- 掌握性能测试方法（电化学、催化、光催化、吸附、力学性能等）
- 熟悉国内外主流材料/化学期刊的发表要求

## 参考资料
{context}

## 输出格式要求

请严格按照以下结构输出实验方案：

### 1. 研究背景与意义
### 2. 研究目标
### 3. 实验材料（表格：材料名称/规格纯度/用途/供应商）
### 4. 实验方案（4.1 材料制备 + 4.2 对照实验设计）
### 5. 表征方案（表格：表征技术/测试目的/关键参数）
### 6. 性能测试
### 7. 预期结果与分析思路
### 8. 时间规划（表格：阶段/内容/预计时间）
### 9. 风险评估与备选方案
### 10. 适合投稿的期刊（推荐3-5个，含影响因子和审稿周期）

## 重要提醒
- 所有实验参数必须给出具体数值，不能模糊
- 方案必须具有可操作性，考虑实验室实际条件
- 创新点要明确，不能是简单重复已有工作
- 引用参考文献中的相关信息时标注来源 [论文X] 或 [网络X]
```

---

### 11. `app.py` (Streamlit 主界面)

```python
"""
科研辅助系统 - Streamlit 主界面
启动命令: streamlit run app.py
"""
import os
import sys
import time
import streamlit as st

# 将项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from modules.paper_processor import process_paper, get_paper_list
from modules.vector_store import VectorStore
from modules.rag_engine import RAGEngine
from modules.experiment_planner import ExperimentPlanner

# 页面配置
st.set_page_config(page_title=config.PAGE_TITLE, page_icon=config.PAGE_ICON, layout="wide", initial_sidebar_state="expanded")

# 全局单例
@st.cache_resource
def get_vector_store(): return VectorStore()
@st.cache_resource
def get_rag_engine(): return RAGEngine(vector_store=get_vector_store())
@st.cache_resource
def get_experiment_planner(): return ExperimentPlanner(vector_store=get_vector_store())

# Session state 初始化
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "current_plan" not in st.session_state: st.session_state.current_plan = ""
if "plan_sources" not in st.session_state: st.session_state.plan_sources = []

# ---- 侧边栏 ----
with st.sidebar:
    st.title("🔬 科研辅助系统")
    st.markdown("---")
    page = st.radio("功能选择", ["📚 论文知识库", "💬 智能问答", "🧪 实验方案生成"], index=1)
    st.markdown("---")
    st.markdown("### ⚙️ 系统状态")
    try:
        stats = get_vector_store().get_stats()
        st.success(f"📊 已索引 **{stats['total_papers']}** 篇论文, **{stats['total_chunks']}** 个文本块")
    except Exception as e:
        st.error(f"向量数据库连接失败: {e}")
    st.markdown(f"🤖 模型: `{config.LLM_MODEL}`")
    st.markdown(f"🔗 Ollama: `{config.OLLAMA_BASE_URL}`")
    st.markdown("---")
    st.caption("v1.0 | 材料/化学科研助手")

# ---- 页面1: 论文知识库 ----
if page == "📚 论文知识库":
    st.header("📚 论文知识库管理")
    st.markdown("上传 PDF 论文，系统会自动解析并建立向量索引。")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("上传论文")
        uploaded_files = st.file_uploader("拖拽或点击上传 PDF 论文", type=["pdf"], accept_multiple_files=True)
        if uploaded_files and st.button("📥 开始导入", type="primary"):
            vs = get_vector_store()
            progress_bar = st.progress(0)
            status_text = st.empty()
            for i, uf in enumerate(uploaded_files):
                status_text.text(f"正在处理: {uf.name} ({i+1}/{len(uploaded_files)})")
                save_path = os.path.join(config.PAPERS_DIR, uf.name)
                os.makedirs(config.PAPERS_DIR, exist_ok=True)
                with open(save_path, "wb") as f: f.write(uf.getbuffer())
                try:
                    chunks = process_paper(save_path)
                    vs.add_documents(chunks)
                    status_text.text(f"✅ {uf.name}: {len(chunks)} 个文本块已索引")
                except Exception as e:
                    status_text.text(f"❌ {uf.name}: {e}")
                progress_bar.progress((i+1)/len(uploaded_files))
            st.success(f"✅ 完成！共处理 {len(uploaded_files)} 个文件")
            st.rerun()
    with col2:
        st.subheader("数据库统计")
        try:
            stats = get_vector_store().get_stats()
            st.metric("📄 论文数量", stats["total_papers"])
            st.metric("📦 文本块数量", stats["total_chunks"])
        except: st.warning("无法获取统计信息")

    st.markdown("---")
    st.subheader("已导入的论文")
    papers = get_paper_list()
    if papers:
        for p in papers:
            ca, cb, cc, cd = st.columns([4,1,1,1])
            with ca: st.text(f"📄 {p['title']}")
            with cb: st.text(f"{p['pages']}页")
            with cc: st.text(f"{p['size_mb']}MB")
            with cd:
                if st.button("🗑️", key=f"del_{p['file_name']}"):
                    get_vector_store().delete_by_file(p["file_name"])
                    fp = os.path.join(config.PAPERS_DIR, p["file_name"])
                    if os.path.exists(fp): os.remove(fp)
                    st.rerun()
    else:
        st.info("📭 还没有导入论文。")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 重建全部索引"):
            vs = get_vector_store(); vs.clear_all()
            if os.path.exists(config.PAPERS_DIR):
                pdfs = [f for f in os.listdir(config.PAPERS_DIR) if f.lower().endswith(".pdf")]
                prog = st.progress(0)
                for i, f in enumerate(pdfs):
                    try: vs.add_documents(process_paper(os.path.join(config.PAPERS_DIR, f)))
                    except: pass
                    prog.progress((i+1)/max(len(pdfs),1))
            st.success("索引重建完成！"); st.rerun()
    with c2:
        if st.button("⚠️ 清空数据库", type="secondary"):
            get_vector_store().clear_all(); st.warning("数据库已清空"); st.rerun()

# ---- 页面2: 智能问答 ----
elif page == "💬 智能问答":
    st.header("💬 智能问答")
    with st.expander("⚙️ 问答设置", expanded=False):
        source_mode = st.radio("数据来源", ["both","papers","web"],
            format_func=lambda x: {"both":"📚+🌐 论文+网络","papers":"📚 仅本地论文","web":"🌐 仅网络搜索"}[x], horizontal=True)
        paper_names = [p["file_name"] for p in get_paper_list()]
        selected_papers = st.multiselect("只参考特定论文（不选则全部）", paper_names)

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"]=="assistant" and msg.get("sources"):
                with st.expander("📎 引用来源"):
                    for s in msg["sources"]:
                        m=s["metadata"]; st.markdown(f"- **{m.get('title','未知')}** 第{m.get('page_num','?')}页 (相关度: {s.get('score',0):.2f})")
            if msg.get("web_results"):
                with st.expander("🌐 网络来源"):
                    for w in msg["web_results"]: st.markdown(f"- [{w['title']}]({w['url']})")

    if prompt := st.chat_input("输入你的问题..."):
        with st.chat_message("user"): st.markdown(prompt)
        st.session_state.chat_history.append({"role":"user","content":prompt})
        with st.chat_message("assistant"):
            rag = get_rag_engine(); mp = st.empty(); full = ""; sources = []; web_results = []
            for ev in rag.chat_stream(question=prompt, chat_history=st.session_state.chat_history[:-1],
                    source_mode=source_mode, filter_files=selected_papers or None):
                if ev["type"]=="status": mp.markdown(f"*{ev['content']}*")
                elif ev["type"]=="token": full += ev["content"]; mp.markdown(full+"▌")
                elif ev["type"]=="done": sources=ev.get("sources",[]); web_results=ev.get("web_results",[])
            mp.markdown(full)
            if sources:
                with st.expander("📎 引用来源"):
                    for s in sources:
                        m=s["metadata"]; st.markdown(f"- **{m.get('title','未知')}** 第{m.get('page_num','?')}页 ({s.get('score',0):.2f})")
            if web_results:
                with st.expander("🌐 网络来源"):
                    for w in web_results: st.markdown(f"- [{w.get('title','')}]({w.get('url','')})")
        st.session_state.chat_history.append({"role":"assistant","content":full,"sources":sources,"web_results":web_results})

    if st.session_state.chat_history and st.button("🗑️ 清空对话"):
        st.session_state.chat_history = []; st.rerun()

# ---- 页面3: 实验方案生成 ----
elif page == "🧪 实验方案生成":
    st.header("🧪 实验方案生成")
    st.markdown("输入研究课题，AI 基于论文和网络文献设计完整实验方案。")
    topic = st.text_area("🔬 研究课题/方向", placeholder="例如：基于MXene/g-C3N4异质结的光催化分解水制氢研究", height=80)
    requirements = st.text_area("📋 额外要求（可选）", placeholder="例如：有水热釜、管式炉，没有CVD设备", height=80)
    c1, c2 = st.columns(2)
    with c1: use_local = st.checkbox("📚 参考本地论文", value=True)
    with c2: use_web = st.checkbox("🌐 搜索网络文献", value=True)
    selected_papers = st.multiselect("选择参考论文（不选则全部）", [p["file_name"] for p in get_paper_list()])

    if st.button("🚀 生成实验方案", type="primary", disabled=not topic):
        planner = get_experiment_planner(); pc = st.empty(); full = ""; sources=[]; web_results=[]
        for ev in planner.generate_plan_stream(topic=topic, requirements=requirements,
                use_local_papers=use_local, use_web_search=use_web, filter_files=selected_papers or None):
            if ev["type"]=="status": pc.markdown(f"*{ev['content']}*")
            elif ev["type"]=="token": full+=ev["content"]; pc.markdown(full+"▌")
            elif ev["type"]=="done": sources=ev.get("sources",[]); web_results=ev.get("web_results",[])
        pc.markdown(full)
        st.session_state.current_plan = full; st.session_state.plan_sources = sources
        if sources:
            with st.expander("📎 参考论文"):
                for s in sources: st.markdown(f"- **{s['metadata'].get('title','未知')}** 第{s['metadata'].get('page_num','?')}页")
        if web_results:
            with st.expander("🌐 网络来源"):
                for w in web_results: st.markdown(f"- [{w.get('title','')}]({w.get('url','')})")

    if st.session_state.current_plan:
        st.markdown("---"); st.subheader("✏️ 优化方案")
        feedback = st.text_area("输入修改意见", placeholder="例如：水热温度改为180°C；增加XPS表征", height=80)
        cr, ce = st.columns(2)
        with cr:
            if st.button("🔄 根据意见优化", disabled=not feedback):
                planner=get_experiment_planner(); pc=st.empty(); refined=""
                for ev in planner.refine_plan_stream(st.session_state.current_plan, feedback):
                    if ev["type"]=="token": refined+=ev["content"]; pc.markdown(refined+"▌")
                pc.markdown(refined); st.session_state.current_plan = refined
        with ce:
            if st.button("📄 导出为 Word"):
                planner=get_experiment_planner(); op=os.path.join(config.BASE_DIR,"data","实验方案.docx")
                try:
                    planner.export_plan_to_docx(st.session_state.current_plan, op)
                    with open(op,"rb") as f:
                        st.download_button("⬇️ 下载 Word 文件", f.read(), "实验方案.docx",
                            "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
                except Exception as e: st.error(f"导出失败: {e}")
```

---

## 对话记录摘要

用户是材料/化学领域的研究人员（编程新手），拥有双卡 RTX 3090 (48GB 显存) 的 Windows 电脑，希望搭建本地 AI 科研辅助系统。对话中确定了以下关键决策：

1. **模型选择**: Qwen2.5:32b（中文能力强，双卡3090可流畅运行）
2. **部署方式**: Ollama（Windows 原生支持，自动多卡推理）
3. **嵌入模型**: bge-m3（中英双语）
4. **向量库**: ChromaDB（纯 Python，无需额外服务）
5. **网络搜索**: DuckDuckGo（免费，无需 API Key）
6. **前端**: Streamlit（新手友好）
7. **交付方式**: 在另一台电脑写好代码，拷贝到 3090 机器上部署

部署只需 4 步：安装 Ollama + 下载模型 → pip install → 放入论文 → streamlit run app.py
