"""
RAG-Anything / LightRAG backend adapter.

This module is the single local knowledge backend used by the app. It keeps
the Streamlit UI insulated from upstream API changes in RAG-Anything and
LightRAG, and intentionally does not depend on the old ChromaDB vector store.
"""
from __future__ import annotations

import asyncio
import base64
import inspect
import json
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import requests

import config


MANIFEST_FILE = "index_manifest.json"


@dataclass
class QueryResult:
    answer: str
    sources: List[Dict[str, Any]]
    raw: Any = None
    raw_retrieval: Any = None
    native_sources: List[Any] = None
    retrieval_mode: str = ""


async def ollama_llm_model_func(
    prompt: str,
    system_prompt: str = None,
    history_messages=None,
    **kwargs,
):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    for msg in history_messages or []:
        if isinstance(msg, dict) and msg.get("content"):
            messages.append({"role": msg.get("role", "user"), "content": msg["content"]})
    messages.append({"role": "user", "content": prompt})
    return ollama_chat(messages, model=config.LIGHTRAG_LLM_MODEL)


async def ollama_vision_model_func(
    prompt: str,
    image_data=None,
    messages=None,
    **kwargs,
):
    images = normalize_images(image_data or kwargs.get("image") or kwargs.get("images"))
    payload = {
        "model": config.LIGHTRAG_VISION_MODEL,
        "prompt": prompt,
        "images": images,
        "stream": False,
        "keep_alive": config.LLM_KEEP_ALIVE,
    }
    response = requests.post(
        f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/generate",
        json=payload,
        timeout=config.LLM_REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json().get("response", "")


async def ollama_embedding_func(texts: Iterable[str]):
    if isinstance(texts, str):
        texts = [texts]
    embeddings = []
    for text in texts:
        payload = {"model": config.LIGHTRAG_EMBEDDING_MODEL, "prompt": text}
        response = requests.post(
            f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/embeddings",
            json=payload,
            timeout=config.LLM_REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        embeddings.append(response.json().get("embedding", []))
    return np.asarray(embeddings, dtype=np.float32)


def ollama_chat(messages: List[Dict[str, str]], model: str) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "think": config.LLM_ALLOW_THINKING,
        "stream": False,
        "keep_alive": config.LLM_KEEP_ALIVE,
        "options": {
            "num_ctx": config.LLM_NUM_CTX,
            "num_predict": config.LLM_STABLE_NUM_PREDICT,
            "temperature": config.LLM_TEMPERATURE,
            "top_p": config.LLM_TOP_P,
        },
    }
    response = requests.post(
        f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/chat",
        json=payload,
        timeout=config.LLM_REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json().get("message", {}).get("content", "")


def normalize_images(image_data: Any) -> List[str]:
    if not image_data:
        return []
    if not isinstance(image_data, list):
        image_data = [image_data]

    images = []
    for image in image_data:
        if isinstance(image, bytes):
            images.append(base64.b64encode(image).decode("utf-8"))
        elif isinstance(image, str) and os.path.exists(image):
            with open(image, "rb") as f:
                images.append(base64.b64encode(f.read()).decode("utf-8"))
        elif isinstance(image, str):
            images.append(image.split(",", 1)[-1])
    return images


class RAGAnythingEngine:
    """Stable adapter around RAG-Anything / LightRAG."""

    def __init__(
        self,
        working_dir: str | None = None,
        output_dir: str | None = None,
    ):
        self.working_dir = Path(working_dir or config.LIGHTRAG_WORKING_DIR)
        self.output_dir = Path(output_dir or config.LIGHTRAG_OUTPUT_DIR)
        self.manifest_path = self.working_dir / MANIFEST_FILE
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._rag = None

    # ------------------------------------------------------------------
    # Public API used by Streamlit / RAGEngine / ExperimentPlanner
    # ------------------------------------------------------------------

    def index_paper(self, pdf_path: str) -> Dict[str, Any]:
        """Parse and index one PDF through RAG-Anything."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"论文文件不存在: {pdf_path}")

        rag = self._get_rag()
        started = time.time()

        result = self._call_process_document(rag, str(path))
        self._call_finalize_index(rag)
        elapsed = time.time() - started

        entry = {
            "file_name": path.name,
            "title": path.stem,
            "file_path": str(path),
            "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "indexed",
            "backend": "raganything_lightrag",
            "elapsed_seconds": round(elapsed, 1),
        }
        self._upsert_manifest(entry)

        return {
            "file_name": path.name,
            "status": "indexed",
            "elapsed_seconds": elapsed,
            "raw_result": self._safe_repr(result),
        }

    def query(
        self,
        question: str,
        mode: str | None = None,
        filter_files: Optional[List[str]] = None,
    ) -> QueryResult:
        """Run a LightRAG query and normalize the result."""
        rag = self._get_rag()
        mode = mode or config.RAGANYTHING_DEFAULT_MODE
        prompt = self._with_file_filter(question, filter_files)
        raw = self._call_query(rag, prompt, mode)
        answer = self._extract_answer(raw)
        sources = self._extract_sources(raw, filter_files)
        raw_retrieval = self._json_safe(raw)
        native_sources = self._extract_native_sources(raw, filter_files)

        if not sources:
            sources = self._sources_from_manifest(filter_files)

        return QueryResult(
            answer=answer,
            sources=sources,
            raw=raw,
            raw_retrieval=raw_retrieval,
            native_sources=native_sources,
            retrieval_mode=mode,
        )

    def stream_query(
        self,
        question: str,
        mode: str | None = None,
        filter_files: Optional[List[str]] = None,
    ):
        """Yield token-like chunks. RAG-Anything query is normalized to stream events."""
        result = self.query(question=question, mode=mode, filter_files=filter_files)
        for chunk in self._chunk_text(result.answer):
            yield {"type": "token", "content": chunk}
        yield {
            "type": "done",
            "sources": result.sources,
            "raw_retrieval": result.raw_retrieval,
            "native_sources": result.native_sources,
            "retrieval_mode": result.retrieval_mode,
        }

    def delete_document(self, file_name: str) -> None:
        """Remove a document from the local manifest and call upstream deletion if present."""
        if self._rag is not None:
            for method_name in ("delete_by_doc_id", "delete_document", "adelete_by_doc_id"):
                if hasattr(self._rag, method_name):
                    method = getattr(self._rag, method_name)
                    try:
                        result = method(file_name)
                        if inspect.isawaitable(result):
                            self._run_async(result)
                        break
                    except Exception:
                        break

        manifest = self._load_manifest()
        manifest["documents"] = [
            doc for doc in manifest["documents"]
            if doc.get("file_name") != file_name
        ]
        self._save_manifest(manifest)

    def clear_all(self) -> None:
        """Clear the LightRAG/RAG-Anything working data without deleting PDFs."""
        if self.working_dir.exists():
            shutil.rmtree(self.working_dir)
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._rag = None
        self._save_manifest({"documents": []})

    def rebuild_index(self, papers_dir: str) -> Dict[str, Any]:
        """Rebuild the new backend index from source PDFs."""
        self.clear_all()
        pdfs = sorted(Path(papers_dir).glob("*.pdf"))
        failed = []
        indexed = 0

        for pdf in pdfs:
            try:
                self.index_paper(str(pdf))
                indexed += 1
            except Exception as exc:
                failed.append({"file_name": pdf.name, "error": str(exc)})

        return {"total": len(pdfs), "indexed": indexed, "failed": failed}

    def get_stats(self) -> Dict[str, Any]:
        """Return UI-friendly stats based on the new backend manifest."""
        manifest = self._load_manifest()
        docs = [
            doc for doc in manifest.get("documents", [])
            if doc.get("status") == "indexed"
        ]
        graph_files = list(self.working_dir.glob("**/*"))
        return {
            "backend": "RAG-Anything / LightRAG",
            "total_papers": len(docs),
            "total_chunks": 0,
            "total_nodes": len([p for p in graph_files if p.is_file()]),
            "paper_files": [doc.get("file_name") for doc in docs],
            "documents": docs,
            "working_dir": str(self.working_dir),
        }

    def retrieve(
        self,
        question: str,
        mode: str | None = None,
        filter_files: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Compatibility helper for code that wants source-like retrieval results."""
        return self.query(question, mode=mode, filter_files=filter_files).sources

    # ------------------------------------------------------------------
    # Upstream initialization and flexible invocation
    # ------------------------------------------------------------------

    def _get_rag(self):
        if self._rag is not None:
            return self._rag

        self._configure_openai_compatible_env()

        try:
            from raganything import RAGAnything, RAGAnythingConfig
        except ImportError as exc:
            raise RuntimeError(
                "RAG-Anything 未安装。请在 WSL/当前 Python 环境执行："
                "pip install -r requirements.txt"
            ) from exc

        config_kwargs = {
            "working_dir": str(self.working_dir),
            "output_dir": str(self.output_dir),
            "parser_output_dir": str(self.output_dir),
            "parser": config.RAGANYTHING_PARSER,
            "parse_method": config.RAGANYTHING_PARSE_METHOD,
            "enable_image_processing": config.RAGANYTHING_ENABLE_IMAGE_PROCESSING,
            "enable_table_processing": config.RAGANYTHING_ENABLE_TABLE_PROCESSING,
            "enable_equation_processing": config.RAGANYTHING_ENABLE_EQUATION_PROCESSING,
        }
        rag_config = self._construct_with_supported_kwargs(RAGAnythingConfig, config_kwargs)

        rag_kwargs = {
            "config": rag_config,
            "llm_model_func": ollama_llm_model_func,
            "vision_model_func": ollama_vision_model_func,
            "embedding_func": self._make_embedding_func(),
            "lightrag_kwargs": self._lightrag_kwargs(),
        }
        self._rag = self._construct_with_supported_kwargs(RAGAnything, rag_kwargs)
        return self._rag

    def _call_process_document(self, rag: Any, pdf_path: str) -> Any:
        pdf = Path(pdf_path)
        for method_name in (
            "process_document_complete",
            "aprocess_document_complete",
            "process_document",
            "aprocess_document",
            "insert",
            "ainsert",
        ):
            if not hasattr(rag, method_name):
                continue

            method = getattr(rag, method_name)
            if "process_document" in method_name:
                kwargs = {
                    "file_path": pdf_path,
                    "output_dir": str(self.output_dir),
                    "parse_method": config.RAGANYTHING_PARSE_METHOD,
                    "file_name": pdf.name,
                    "backend": config.RAGANYTHING_MINERU_BACKEND,
                    "lang": config.RAGANYTHING_MINERU_LANG,
                    "formula": config.RAGANYTHING_MINERU_FORMULA,
                    "table": config.RAGANYTHING_MINERU_TABLE,
                }
                return self._call_with_supported_kwargs(method, kwargs, positional=[pdf_path])

            return self._call_with_supported_kwargs(method, {}, positional=[pdf_path])

        raise RuntimeError("RAG-Anything 实例没有可用的文档处理方法。")

    def _call_query(self, rag: Any, question: str, mode: str) -> Any:
        for method_name in ("query", "aquery"):
            if not hasattr(rag, method_name):
                continue

            method = getattr(rag, method_name)
            kwargs = {
                "query": question,
                "question": question,
                "mode": mode,
                "param": self._make_query_param(mode),
                "include_references": True,
            }
            return self._call_with_supported_kwargs(method, kwargs, positional=[question])

        raise RuntimeError("RAG-Anything 实例没有可用的 query/aquery 方法。")

    def _call_finalize_index(self, rag: Any) -> None:
        for method_name in ("finalize", "afinalize", "done", "adone"):
            if not hasattr(rag, method_name):
                continue
            try:
                result = getattr(rag, method_name)()
                if inspect.isawaitable(result):
                    self._run_async(result)
            except Exception:
                pass
            return

    def _make_query_param(self, mode: str) -> Any:
        try:
            from lightrag import QueryParam
            return QueryParam(
                mode=mode,
                top_k=config.RETRIEVAL_TOP_K,
                chunk_top_k=config.RETRIEVAL_TOP_K,
                max_total_tokens=config.MAX_RAG_CONTEXT_CHARS,
                include_references=True,
            )
        except Exception:
            return None

    def _lightrag_kwargs(self) -> Dict[str, Any]:
        return {
            "working_dir": str(self.working_dir),
            "llm_model_func": ollama_llm_model_func,
            "embedding_func": self._make_embedding_func(),
            "llm_model_name": config.LIGHTRAG_LLM_MODEL,
            "top_k": config.RETRIEVAL_TOP_K,
            "chunk_top_k": config.RETRIEVAL_TOP_K,
            "chunk_token_size": config.CHUNK_SIZE,
            "chunk_overlap_token_size": config.CHUNK_OVERLAP,
            "max_total_tokens": config.MAX_RAG_CONTEXT_CHARS,
            "summary_context_size": config.MAX_RAG_CONTEXT_CHARS,
            "llm_model_max_async": 1,
            "embedding_func_max_async": 1,
            "default_llm_timeout": config.LLM_REQUEST_TIMEOUT,
            "default_embedding_timeout": config.LLM_REQUEST_TIMEOUT,
        }

    def _construct_with_supported_kwargs(self, cls: Any, kwargs: Dict[str, Any]) -> Any:
        try:
            signature = inspect.signature(cls)
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in signature.parameters.values()
            )
            if accepts_kwargs:
                accepted = {key: value for key, value in kwargs.items() if value is not None}
            else:
                accepted = {
                    key: value for key, value in kwargs.items()
                    if key in signature.parameters and value is not None
                }
            return cls(**accepted)
        except (TypeError, ValueError):
            minimal = {k: v for k, v in kwargs.items() if k == "config" and v is not None}
            if minimal:
                return cls(**minimal)
            return cls()

    def _call_with_supported_kwargs(
        self,
        method: Any,
        kwargs: Dict[str, Any],
        positional: Optional[List[Any]] = None,
    ) -> Any:
        positional = positional or []
        try:
            signature = inspect.signature(method)
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in signature.parameters.values()
            )
            if accepts_kwargs:
                accepted = {key: value for key, value in kwargs.items() if value is not None}
            else:
                accepted = {
                    key: value for key, value in kwargs.items()
                    if key in signature.parameters and value is not None
                }
            if accepted:
                result = method(**accepted)
            else:
                result = method(*positional)
        except (TypeError, ValueError):
            result = method(*positional)

        if inspect.isawaitable(result):
            return self._run_async(result)
        return result

    def _run_async(self, awaitable):
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        if loop.is_running():
            box = {"result": None, "error": None}

            def runner():
                new_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(new_loop)
                try:
                    box["result"] = new_loop.run_until_complete(awaitable)
                except Exception as exc:
                    box["error"] = exc
                finally:
                    new_loop.close()

            thread = threading.Thread(target=runner, daemon=True)
            thread.start()
            thread.join()
            if box["error"]:
                raise box["error"]
            return box["result"]
        return loop.run_until_complete(awaitable)

    # ------------------------------------------------------------------
    # Model functions for upstream packages
    # ------------------------------------------------------------------

    def _make_embedding_func(self):
        try:
            from lightrag.utils import EmbeddingFunc

            return EmbeddingFunc(
                embedding_dim=config.LIGHTRAG_EMBEDDING_DIM,
                max_token_size=config.LIGHTRAG_EMBEDDING_MAX_TOKEN_SIZE,
                func=ollama_embedding_func,
            )
        except ImportError:
            return ollama_embedding_func

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------

    def _extract_answer(self, raw: Any) -> str:
        if raw is None:
            return ""
        if isinstance(raw, str):
            return raw
        if isinstance(raw, dict):
            for key in ("answer", "response", "result", "content", "text"):
                value = raw.get(key)
                if isinstance(value, str):
                    return value
            return json.dumps(raw, ensure_ascii=False, indent=2)
        for attr in ("answer", "response", "result", "content", "text"):
            value = getattr(raw, attr, None)
            if isinstance(value, str):
                return value
        return str(raw)

    def _extract_sources(self, raw: Any, filter_files: Optional[List[str]]) -> List[Dict[str, Any]]:
        candidates = []
        if isinstance(raw, dict):
            for key in ("sources", "contexts", "references", "chunks"):
                value = raw.get(key)
                if isinstance(value, list):
                    candidates.extend(value)
        else:
            for attr in ("sources", "contexts", "references", "chunks"):
                value = getattr(raw, attr, None)
                if isinstance(value, list):
                    candidates.extend(value)

        sources = []
        for idx, item in enumerate(candidates, 1):
            if isinstance(item, str):
                text = item
                meta = {}
            elif isinstance(item, dict):
                text = str(item.get("text") or item.get("content") or item.get("chunk") or "")
                meta = item.get("metadata") or item.get("meta") or {}
            else:
                text = str(item)
                meta = {}

            file_name = meta.get("file_name") or meta.get("source") or meta.get("document")
            if filter_files and file_name and file_name not in filter_files:
                continue
            sources.append({
                "text": text,
                "metadata": {
                    "title": meta.get("title") or file_name or f"LightRAG 来源 {idx}",
                    "file_name": file_name or "",
                    "page_num": meta.get("page_num") or meta.get("page") or "?",
                },
                "score": float(meta.get("score") or item.get("score", 0.0)) if isinstance(item, dict) else 0.0,
            })
        return sources

    def _extract_native_sources(self, raw: Any, filter_files: Optional[List[str]]) -> List[Any]:
        """Return upstream source-like objects with only JSON-safety normalization."""
        candidates = []
        if isinstance(raw, dict):
            for key in ("sources", "contexts", "references", "chunks"):
                value = raw.get(key)
                if isinstance(value, list):
                    candidates.append({"field": key, "items": value})
        else:
            for attr in ("sources", "contexts", "references", "chunks"):
                value = getattr(raw, attr, None)
                if isinstance(value, list):
                    candidates.append({"field": attr, "items": value})

        if not candidates:
            return []

        safe_candidates = []
        for group in candidates:
            items = []
            for item in group["items"]:
                if self._native_item_matches_filter(item, filter_files):
                    items.append(self._json_safe(item))
            if items:
                safe_candidates.append({"field": group["field"], "items": items})
        return safe_candidates

    def _native_item_matches_filter(self, item: Any, filter_files: Optional[List[str]]) -> bool:
        if not filter_files:
            return True
        if isinstance(item, dict):
            meta = item.get("metadata") or item.get("meta") or item
            file_name = meta.get("file_name") or meta.get("source") or meta.get("document")
            return not file_name or file_name in filter_files
        return True

    def _json_safe(self, value: Any) -> Any:
        """Convert upstream objects into something st.json/json.dumps can render."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if is_dataclass(value):
            return self._json_safe(asdict(value))
        if isinstance(value, dict):
            return {str(k): self._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self._json_safe(v) for v in value]
        if hasattr(value, "tolist"):
            try:
                return self._json_safe(value.tolist())
            except Exception:
                pass
        if hasattr(value, "__dict__"):
            try:
                return self._json_safe(vars(value))
            except Exception:
                pass
        return repr(value)

    def _sources_from_manifest(self, filter_files: Optional[List[str]]) -> List[Dict[str, Any]]:
        docs = self._load_manifest().get("documents", [])
        if filter_files:
            docs = [doc for doc in docs if doc.get("file_name") in filter_files]
        return [
            {
                "text": "",
                "metadata": {
                    "title": doc.get("title", doc.get("file_name", "未知论文")),
                    "file_name": doc.get("file_name", ""),
                    "page_num": "?",
                },
                "score": 0.0,
            }
            for doc in docs[: config.RETRIEVAL_TOP_K]
        ]

    def _with_file_filter(self, question: str, filter_files: Optional[List[str]]) -> str:
        if not filter_files:
            return question
        names = "、".join(filter_files)
        return f"{question}\n\n请优先只参考以下论文文件：{names}"

    def _chunk_text(self, text: str, chunk_size: int = 80):
        if not text:
            return
        for i in range(0, len(text), chunk_size):
            yield text[i:i + chunk_size]

    def _normalize_images(self, image_data: Any) -> List[str]:
        return normalize_images(image_data)

    def _safe_repr(self, value: Any) -> str:
        text = repr(value)
        return text[:1000]

    def _configure_openai_compatible_env(self) -> None:
        os.environ.setdefault("OPENAI_API_KEY", config.LIGHTRAG_API_KEY)
        os.environ.setdefault("OPENAI_BASE_URL", config.LIGHTRAG_API_BASE)
        os.environ.setdefault("OPENAI_API_BASE", config.LIGHTRAG_API_BASE)

    # ------------------------------------------------------------------
    # Manifest helpers
    # ------------------------------------------------------------------

    def _load_manifest(self) -> Dict[str, Any]:
        if not self.manifest_path.exists():
            return {"documents": []}
        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return {"documents": []}
        data.setdefault("documents", [])
        return data

    def _save_manifest(self, manifest: Dict[str, Any]) -> None:
        self.working_dir.mkdir(parents=True, exist_ok=True)
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

    def _upsert_manifest(self, entry: Dict[str, Any]) -> None:
        manifest = self._load_manifest()
        docs = [
            doc for doc in manifest["documents"]
            if doc.get("file_name") != entry.get("file_name")
        ]
        docs.append(entry)
        manifest["documents"] = sorted(docs, key=lambda x: x.get("file_name", ""))
        self._save_manifest(manifest)
