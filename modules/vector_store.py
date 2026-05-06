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

        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self):
        """获取或创建 ChromaDB 集合。"""
        return self.client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
        )

    def _refresh_collection(self):
        """刷新集合句柄，用于处理缓存对象指向已删除集合的情况。"""
        self.collection = self._get_or_create_collection()
        return self.collection

    def _is_missing_collection_error(self, error: Exception) -> bool:
        message = str(error).lower()
        return "does not exist" in message and "collection" in message

    def _collection_count(self) -> int:
        try:
            return self.collection.count()
        except Exception as e:
            if self._is_missing_collection_error(e):
                self._refresh_collection()
                return self.collection.count()
            raise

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
            # 生成唯一 ID：文件名 + 页码 + chunk索引
            file_name = chunk["metadata"].get("file_name", "unknown")
            page_num = chunk["metadata"].get("page_num", "unknown")
            chunk_idx = chunk["metadata"].get("chunk_index", i)
            doc_id = f"{file_name}__page_{page_num}__chunk_{chunk_idx}"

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
            try:
                self.collection.upsert(
                    ids=ids[start:end],
                    documents=documents[start:end],
                    metadatas=metadatas[start:end],
                )
            except Exception as e:
                if not self._is_missing_collection_error(e):
                    raise
                self._refresh_collection()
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

        total_docs = self._collection_count()
        if total_docs == 0:
            return []

        query_params = {
            "query_texts": [query],
            "n_results": min(top_k, total_docs),
        }

        if filter_dict:
            query_params["where"] = filter_dict

        try:
            results = self.collection.query(**query_params)
        except Exception as e:
            if not self._is_missing_collection_error(e):
                raise
            self._refresh_collection()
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
        total_docs = self._collection_count()

        # 获取所有不同的论文文件名
        file_names = set()
        if total_docs > 0:
            try:
                try:
                    all_meta = self.collection.get()
                except Exception as e:
                    if not self._is_missing_collection_error(e):
                        raise
                    self._refresh_collection()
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
        try:
            self.client.delete_collection(config.CHROMA_COLLECTION_NAME)
        except Exception as e:
            if not self._is_missing_collection_error(e):
                raise
        self._refresh_collection()


class OllamaEmbeddingFunction:
    """
    通过 Ollama API 生成文本嵌入向量
    兼容 ChromaDB 的 EmbeddingFunction 接口
    """

    def __init__(self, model_name: str, base_url: str):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")

    def name(self) -> str:
        """Return a stable name required by newer ChromaDB versions."""
        return f"ollama-{self.model_name}"

    def get_config(self) -> Dict:
        """Return serializable config for ChromaDB embedding-function metadata."""
        return {
            "model_name": self.model_name,
            "base_url": self.base_url,
        }

    def __call__(self, input: List[str]) -> List[List[float]]:
        """生成文档文本的嵌入向量。"""
        return self._embed(input)

    def embed_query(self, input: List[str]) -> List[List[float]]:
        """生成查询文本的嵌入向量。"""
        return self._embed(input)

    def embed_with_retries(self, input: List[str], **retry_kwargs) -> List[List[float]]:
        """ChromaDB retry hook; Ollama request retry is handled by the caller."""
        return self._embed(input)

    def _embed(self, input: List[str]) -> List[List[float]]:
        """通过 Ollama API 生成文本嵌入向量。"""
        import requests

        embeddings = []
        batch_size = 32
        for start in range(0, len(input), batch_size):
            batch = input[start:start + batch_size]
            try:
                response = requests.post(
                    f"{self.base_url}/api/embed",
                    json={
                        "model": self.model_name,
                        "input": batch,
                    },
                    timeout=300,
                )
                response.raise_for_status()
                data = response.json()
                embeddings.extend(data["embeddings"])
            except Exception as e:
                print(f"  ⚠️ 批量 Embedding 生成失败: {e}")
                # 返回零向量作为 fallback，保证批量导入不中断
                embeddings.extend([[0.0] * 1024 for _ in batch])

        return embeddings
