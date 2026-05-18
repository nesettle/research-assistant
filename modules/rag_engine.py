"""
RAG question-answering engine.

The local knowledge backend is RAG-Anything / LightRAG only. ChromaDB is not
used in this runtime path.
"""
from typing import Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import config
from modules.ollama_client import OllamaRawChat
from modules.raganything_engine import RAGAnythingEngine
from modules.web_search import web_search


class RAGEngine:
    """RAG-Anything / LightRAG backed QA engine."""

    def __init__(self, backend: RAGAnythingEngine = None):
        self.backend = backend or RAGAnythingEngine()
        self.llm = OllamaRawChat(
            model=config.LLM_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
            num_ctx=config.LLM_NUM_CTX,
            num_predict=config.LLM_NUM_PREDICT,
            top_p=config.LLM_TOP_P,
            keep_alive=config.LLM_KEEP_ALIVE,
            timeout=config.LLM_REQUEST_TIMEOUT,
            allow_thinking=config.LLM_ALLOW_THINKING,
        )
        self.rag_prompt_template = self._load_prompt("rag_prompt.txt")

    def chat(
        self,
        question: str,
        chat_history: List[Dict] = None,
        source_mode: str = "both",
        filter_files: List[str] = None,
        retrieval_mode: str = None,
    ) -> Dict:
        chat_history = chat_history or []
        paper_sources = []
        web_results = []
        raw_retrieval = None
        native_sources = []
        retrieval_mode = retrieval_mode or config.RAGANYTHING_DEFAULT_MODE

        if source_mode in ("papers", "both"):
            result = self.backend.query(
                question=question,
                mode=retrieval_mode,
                filter_files=filter_files,
            )
            paper_sources = result.sources
            raw_retrieval = result.raw_retrieval
            native_sources = result.native_sources
            if source_mode == "papers":
                return {
                    "answer": result.answer,
                    "sources": paper_sources,
                    "raw_retrieval": raw_retrieval,
                    "native_sources": native_sources,
                    "retrieval_mode": result.retrieval_mode,
                    "web_results": [],
                }

        if source_mode in ("web", "both"):
            try:
                web_results = web_search(question, max_results=config.WEB_SEARCH_MAX_RESULTS)
            except Exception as exc:
                web_results = [{"title": "搜索失败", "snippet": str(exc), "url": ""}]

        context = self._build_context(paper_sources, web_results)
        messages = self._build_messages(question, context, chat_history)
        try:
            answer = self.llm.invoke(messages)
        except Exception as exc:
            answer = f"回答生成失败：{exc}"

        return {
            "answer": answer,
            "sources": paper_sources,
            "raw_retrieval": raw_retrieval,
            "native_sources": native_sources,
            "retrieval_mode": retrieval_mode,
            "web_results": web_results,
        }

    def retrieve(
        self,
        question: str,
        source_mode: str = "both",
        filter_files: List[str] = None,
        retrieval_mode: str = None,
    ) -> Dict:
        paper_sources = []
        web_results = []

        if source_mode in ("papers", "both"):
            paper_sources = self.backend.retrieve(
                question=question,
                mode=retrieval_mode or config.RAGANYTHING_DEFAULT_MODE,
                filter_files=filter_files,
            )

        if source_mode in ("web", "both"):
            try:
                web_results = web_search(question, max_results=config.WEB_SEARCH_MAX_RESULTS)
            except Exception as exc:
                web_results = [{"title": "搜索失败", "snippet": str(exc), "url": ""}]

        return {"sources": paper_sources, "web_results": web_results}

    def generate(
        self,
        question: str,
        paper_sources: List[Dict],
        web_results: List[Dict],
        chat_history: List[Dict] = None,
    ) -> str:
        chat_history = chat_history or []
        context = self._build_context(paper_sources, web_results)
        messages = self._build_messages(question, context, chat_history)
        return self.llm.invoke(messages)

    def chat_stream(
        self,
        question: str,
        chat_history: List[Dict] = None,
        source_mode: str = "both",
        filter_files: List[str] = None,
        retrieval_mode: str = None,
    ):
        chat_history = chat_history or []
        paper_sources = []
        web_results = []
        raw_retrieval = None
        native_sources = []
        retrieval_mode = retrieval_mode or config.RAGANYTHING_DEFAULT_MODE

        if source_mode in ("papers", "both"):
            yield {"type": "status", "content": f"📚 正在使用 LightRAG {retrieval_mode} 模式检索本地论文..."}
            try:
                result = self.backend.query(
                    question=question,
                    mode=retrieval_mode,
                    filter_files=filter_files,
                )
                paper_sources = result.sources
                raw_retrieval = result.raw_retrieval
                native_sources = result.native_sources
                yield {"type": "status", "content": f"📚 LightRAG 返回 {len(paper_sources)} 条来源"}
                if source_mode == "papers":
                    for chunk in self._chunk_text(result.answer):
                        yield {"type": "token", "content": chunk}
                    yield {
                        "type": "done",
                        "sources": paper_sources,
                        "raw_retrieval": raw_retrieval,
                        "native_sources": native_sources,
                        "retrieval_mode": result.retrieval_mode,
                        "web_results": [],
                    }
                    return
            except Exception as exc:
                yield {"type": "token", "content": f"\n\n[LightRAG 检索/生成失败：{exc}]"}
                yield {"type": "done", "sources": [], "web_results": []}
                return

        if source_mode in ("web", "both"):
            yield {"type": "status", "content": "🌐 正在搜索网络..."}
            try:
                web_results = web_search(question, max_results=config.WEB_SEARCH_MAX_RESULTS)
                yield {"type": "status", "content": f"🌐 找到 {len(web_results)} 条搜索结果"}
            except Exception as exc:
                web_results = []
                yield {"type": "status", "content": f"🌐 网络搜索失败: {exc}"}

        context = self._build_context(paper_sources, web_results)
        messages = self._build_messages(question, context, chat_history)

        yield {"type": "status", "content": "🤔 正在生成回答..."}
        try:
            for event in self.llm.invoke_stream(messages):
                yield event
        except Exception as exc:
            yield {"type": "token", "content": f"\n\n[回答生成失败：{exc}]"}
            yield {"type": "done"}

        yield {
            "type": "done",
            "sources": paper_sources,
            "raw_retrieval": raw_retrieval,
            "native_sources": native_sources,
            "retrieval_mode": retrieval_mode,
            "web_results": web_results,
        }

    def _build_context(self, paper_sources: list, web_results: list) -> str:
        parts = []
        used_chars = 0
        max_chars = config.MAX_RAG_CONTEXT_CHARS

        def add_part(text: str) -> bool:
            nonlocal used_chars
            if not text:
                return True
            remaining = max_chars - used_chars
            if remaining <= 0:
                return False
            if len(text) > remaining:
                text = text[:remaining] + "\n（参考资料已按长度截断）"
            parts.append(text)
            used_chars += len(text)
            return used_chars < max_chars

        if paper_sources:
            add_part("=== 本地论文参考（RAG-Anything / LightRAG）===")
            for i, src in enumerate(paper_sources, 1):
                meta = src.get("metadata", {})
                title = meta.get("title", "未知论文")
                page = meta.get("page_num", "?")
                score = src.get("score", 0)
                text = src.get("text", "")
                if not add_part(f"[论文{i}] 《{title}》第{page}页 (相关度: {score})\n{text}"):
                    break

        if web_results:
            add_part("\n=== 网络搜索结果 ===")
            for i, result in enumerate(web_results, 1):
                if not add_part(
                    f"[网络{i}] {result.get('title', '')}\n"
                    f"链接: {result.get('url', '')}\n"
                    f"{result.get('snippet', '')}"
                ):
                    break

        return "\n\n".join(parts) if parts else "（未找到相关参考资料）"

    def _build_messages(self, question: str, context: str, chat_history: list) -> list:
        system_prompt = self.rag_prompt_template.format(context=context)
        messages = [SystemMessage(content=system_prompt)]

        recent_history = chat_history[-config.MAX_CHAT_HISTORY * 2:] if chat_history else []
        recent_history = self._trim_history_by_chars(recent_history, config.MAX_CHAT_HISTORY_CHARS)
        for msg in recent_history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))

        messages.append(HumanMessage(content=question))
        return messages

    def _trim_history_by_chars(self, chat_history: list, max_chars: int) -> list:
        if not chat_history or max_chars <= 0:
            return []
        trimmed = []
        used = 0
        for msg in reversed(chat_history):
            content = str(msg.get("content", ""))
            if not content:
                continue
            remaining = max_chars - used
            if remaining <= 0:
                break
            if len(content) > remaining:
                content = content[-remaining:]
            trimmed.append({**msg, "content": content})
            used += len(content)
        return list(reversed(trimmed))

    def _chunk_text(self, text: str, chunk_size: int = 80):
        for i in range(0, len(text or ""), chunk_size):
            yield text[i:i + chunk_size]

    def _load_prompt(self, filename: str) -> str:
        import os

        prompt_path = os.path.join(config.BASE_DIR, "prompts", filename)
        if os.path.exists(prompt_path):
            with open(prompt_path, "r", encoding="utf-8") as f:
                return f.read()
        return (
            "你是一个专业的科研助手，擅长材料科学和化学领域。\n"
            "请基于以下参考资料回答用户的问题。如果参考资料中有相关信息，请引用具体来源。\n"
            "如果参考资料不足以回答问题，请基于你的知识回答，但要说明哪些是来自参考资料，哪些是你的推断。\n\n"
            "参考资料：\n{context}"
        )
