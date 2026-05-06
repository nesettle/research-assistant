"""
RAG（检索增强生成）引擎
从向量数据库检索相关论文片段，结合用户问题生成回答
"""
import os
from typing import List, Dict, Optional

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from modules.vector_store import VectorStore
from modules.web_search import web_search
from modules.ollama_client import OllamaRawChat
import config


class RAGEngine:
    """RAG 检索增强生成引擎"""

    def __init__(self, vector_store: VectorStore = None):
        """
        初始化 RAG 引擎

        Args:
            vector_store: 向量数据库实例，为 None 则自动创建
        """
        self.vector_store = vector_store or VectorStore()

        # 初始化 LLM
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

        # 加载 RAG 提示词模板
        self.rag_prompt_template = self._load_prompt("rag_prompt.txt")

    def chat(
        self,
        question: str,
        chat_history: List[Dict] = None,
        source_mode: str = "both",
        filter_files: List[str] = None,
    ) -> Dict:
        """
        RAG 增强的智能问答

        Args:
            question: 用户问题
            chat_history: 对话历史 [{"role": "user"/"assistant", "content": "..."}, ...]
            source_mode: 数据源模式
                - "papers": 仅本地论文
                - "web": 仅网络搜索
                - "both": 两者结合
            filter_files: 只检索指定论文文件 ["paper1.pdf", ...]

        Returns:
            {
                "answer": "回答文本",
                "sources": [{"text": "...", "source": "...", "score": 0.9}, ...],
                "web_results": [{"title": "...", "url": "...", "snippet": "..."}, ...],
            }
        """
        if chat_history is None:
            chat_history = []

        paper_sources = []
        web_results = []

        # 1. 检索本地论文
        if source_mode in ("papers", "both"):
            filter_dict = None
            if filter_files and len(filter_files) == 1:
                filter_dict = {"file_name": filter_files[0]}

            paper_sources = self.vector_store.search(
                query=question,
                top_k=config.RETRIEVAL_TOP_K,
                filter_dict=filter_dict,
            )

            # 如果指定了多个文件过滤，在结果中过滤
            if filter_files and len(filter_files) > 1:
                paper_sources = [
                    s for s in paper_sources
                    if s["metadata"].get("file_name") in filter_files
                ]

        # 2. 网络搜索
        if source_mode in ("web", "both"):
            try:
                web_results = web_search(question, max_results=config.WEB_SEARCH_MAX_RESULTS)
            except Exception as e:
                web_results = [{"title": "搜索失败", "snippet": str(e), "url": ""}]

        # 3. 组装 prompt
        context = self._build_context(paper_sources, web_results)

        # 4. 构建消息列表
        messages = self._build_messages(question, context, chat_history)

        # 5. 调用 LLM
        try:
            answer = self.llm.invoke(messages)
        except Exception as e:
            answer = f"回答生成失败：{e}"

        return {
            "answer": answer,
            "sources": paper_sources,
            "web_results": web_results,
        }

    def retrieve(
        self,
        question: str,
        source_mode: str = "both",
        filter_files: List[str] = None,
    ) -> Dict:
        """检索本地论文和网络结果，但不调用 LLM。"""
        paper_sources = []
        web_results = []

        if source_mode in ("papers", "both"):
            filter_dict = None
            if filter_files and len(filter_files) == 1:
                filter_dict = {"file_name": filter_files[0]}

            paper_sources = self.vector_store.search(
                query=question,
                top_k=config.RETRIEVAL_TOP_K,
                filter_dict=filter_dict,
            )

            if filter_files and len(filter_files) > 1:
                paper_sources = [
                    s for s in paper_sources
                    if s["metadata"].get("file_name") in filter_files
                ]

        if source_mode in ("web", "both"):
            try:
                web_results = web_search(question, max_results=config.WEB_SEARCH_MAX_RESULTS)
            except Exception as e:
                web_results = [{"title": "搜索失败", "snippet": str(e), "url": ""}]

        return {"sources": paper_sources, "web_results": web_results}

    def generate(
        self,
        question: str,
        paper_sources: List[Dict],
        web_results: List[Dict],
        chat_history: List[Dict] = None,
    ) -> str:
        """基于已检索结果生成回答。"""
        if chat_history is None:
            chat_history = []
        context = self._build_context(paper_sources, web_results)
        messages = self._build_messages(question, context, chat_history)
        return self.llm.invoke(messages)

    def chat_stream(
        self,
        question: str,
        chat_history: List[Dict] = None,
        source_mode: str = "both",
        filter_files: List[str] = None,
    ):
        """
        流式版本的 RAG 问答（用于 Streamlit 实时显示）

        Yields:
            每次 yield 一个字典:
            - {"type": "status", "content": "正在检索..."} 状态更新
            - {"type": "token", "content": "..."} LLM 输出的 token
            - {"type": "done", "sources": [...], "web_results": [...]} 完成
        """
        if chat_history is None:
            chat_history = []

        paper_sources = []
        web_results = []

        # 1. 检索本地论文
        if source_mode in ("papers", "both"):
            yield {"type": "status", "content": "📚 正在检索本地论文..."}

            filter_dict = None
            if filter_files and len(filter_files) == 1:
                filter_dict = {"file_name": filter_files[0]}

            paper_sources = self.vector_store.search(
                query=question,
                top_k=config.RETRIEVAL_TOP_K,
                filter_dict=filter_dict,
            )

            if filter_files and len(filter_files) > 1:
                paper_sources = [
                    s for s in paper_sources
                    if s["metadata"].get("file_name") in filter_files
                ]

            yield {"type": "status", "content": f"📚 找到 {len(paper_sources)} 个相关片段"}

        # 2. 网络搜索
        if source_mode in ("web", "both"):
            yield {"type": "status", "content": "🌐 正在搜索网络..."}
            try:
                web_results = web_search(question, max_results=config.WEB_SEARCH_MAX_RESULTS)
                yield {"type": "status", "content": f"🌐 找到 {len(web_results)} 条搜索结果"}
            except Exception as e:
                web_results = []
                yield {"type": "status", "content": f"🌐 网络搜索失败: {e}"}

        # 3. 组装 prompt
        context = self._build_context(paper_sources, web_results)
        messages = self._build_messages(question, context, chat_history)

        # 4. 流式调用 LLM；若流式连接中断，则回退到一次性生成
        yield {"type": "status", "content": "🤔 正在思考..."}

        try:
            answer = self.llm.invoke(messages)
            if answer:
                yield {"type": "token", "content": answer}
        except Exception as e:
            yield {"type": "token", "content": f"\n\n[回答生成失败：{e}]"}

        yield {
            "type": "done",
            "sources": paper_sources,
            "web_results": web_results,
        }

    def _build_context(self, paper_sources: list, web_results: list) -> str:
        """将检索到的论文片段和网络结果组装为上下文文本"""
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
            add_part("=== 本地论文参考 ===")
            for i, src in enumerate(paper_sources, 1):
                meta = src["metadata"]
                title = meta.get("title", "未知论文")
                page = meta.get("page_num", "?")
                score = src.get("score", 0)
                if not add_part(
                    f"[论文{i}] 《{title}》第{page}页 (相关度: {score})\n{src['text']}"
                ):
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

    def _build_messages(
        self,
        question: str,
        context: str,
        chat_history: list,
    ) -> list:
        """构建发送给 LLM 的消息列表"""
        system_prompt = self.rag_prompt_template.format(context=context)

        messages = [SystemMessage(content=system_prompt)]

        # 添加对话历史（最近 N 轮，并按字符预算裁剪）
        max_history = config.MAX_CHAT_HISTORY * 2  # 每轮2条消息
        recent_history = chat_history[-max_history:] if chat_history else []
        recent_history = self._trim_history_by_chars(
            recent_history,
            max_chars=config.MAX_CHAT_HISTORY_CHARS,
        )

        for msg in recent_history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))

        # 添加当前问题。默认让模型展开分析；用户明确要求简短时尊重原要求。
        messages.append(HumanMessage(content=self._expand_question_if_needed(question)))

        return messages

    def _expand_question_if_needed(self, question: str) -> str:
        """默认提升回答充分度；遇到明确短回答要求时不额外展开。"""
        short_markers = [
            "简短",
            "一句话",
            "两点",
            "2点",
            "三点",
            "3点",
            "四点",
            "4点",
            "只写",
            "不要展开",
            "概括一下",
        ]
        if any(marker in question for marker in short_markers):
            return question

        return (
            f"{question}\n\n"
            "请给出较充分的科研分析回答：先直接给结论，再分 4-6 个要点展开，"
            "每个要点说明依据、机制或意义，并标注来源。"
        )

    def _trim_history_by_chars(self, chat_history: list, max_chars: int) -> list:
        """保留最近历史，避免旧回答把 prompt 撑得过大。"""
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

    def _extract_reasoning_content(self, response) -> str:
        """兼容部分模型把内容放在 reasoning 字段而非 content 的情况。"""
        additional = getattr(response, "additional_kwargs", {}) or {}
        reasoning = additional.get("reasoning_content") or additional.get("reasoning")
        if isinstance(reasoning, str):
            return reasoning
        return ""

    def _load_prompt(self, filename: str) -> str:
        """加载提示词模板文件"""
        prompt_path = os.path.join(config.BASE_DIR, "prompts", filename)
        if os.path.exists(prompt_path):
            with open(prompt_path, "r", encoding="utf-8") as f:
                return f.read()
        else:
            # 默认提示词
            return (
                "你是一个专业的科研助手，擅长材料科学和化学领域。\n"
                "请基于以下参考资料回答用户的问题。如果参考资料中有相关信息，请引用具体来源。\n"
                "如果参考资料不足以回答问题，请基于你的知识回答，但要说明哪些是来自参考资料，哪些是你的推断。\n\n"
                "参考资料：\n{context}"
            )
