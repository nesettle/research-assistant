"""
实验方案生成模块
基于论文知识库和网络搜索，为材料/化学领域生成结构化实验方案
"""
import os
from typing import List, Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from modules.web_search import web_search, scholar_search
from modules.ollama_client import OllamaRawChat
from modules.raganything_engine import RAGAnythingEngine
import config


class ExperimentPlanner:
    """实验方案生成器"""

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

        self.prompt_template = self._load_prompt("experiment_prompt.txt")

    def generate_plan(
        self,
        topic: str,
        requirements: str = "",
        use_local_papers: bool = True,
        use_web_search: bool = True,
        filter_files: List[str] = None,
    ) -> Dict:
        """
        生成实验方案

        Args:
            topic: 研究课题/方向
            requirements: 额外要求（如特定材料、设备限制等）
            use_local_papers: 是否检索本地论文
            use_web_search: 是否搜索网络
            filter_files: 仅参考指定论文

        Returns:
            {
                "plan": "实验方案文本",
                "sources": [...],
                "web_results": [...],
            }
        """
        paper_sources = []
        web_results = []
        raw_retrieval = None
        native_sources = []
        retrieval_mode = config.RAGANYTHING_DEFAULT_MODE

        # 1. 检索本地论文
        if use_local_papers:
            result = self.backend.query(
                question=topic,
                mode=retrieval_mode,
                filter_files=filter_files,
            )
            paper_sources = result.sources
            raw_retrieval = result.raw_retrieval
            native_sources = result.native_sources

        # 2. 网络学术搜索
        if use_web_search:
            try:
                web_results = scholar_search(topic, max_results=config.WEB_SEARCH_MAX_RESULTS)
            except Exception:
                web_results = []

        # 3. 组装上下文
        context = self._build_context(paper_sources, web_results)

        # 4. 构建 prompt
        system_prompt = self.prompt_template.format(context=context)

        user_prompt = f"请为以下研究课题设计一个完整的实验方案：\n\n**研究课题：** {topic}"
        if requirements:
            user_prompt += f"\n\n**额外要求：** {requirements}"

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        # 5. 调用 LLM
        try:
            plan = self.llm.invoke(messages)
        except Exception as e:
            plan = f"实验方案生成失败：{e}"

        return {
            "plan": plan,
            "sources": paper_sources,
            "raw_retrieval": raw_retrieval,
            "native_sources": native_sources,
            "retrieval_mode": retrieval_mode,
            "web_results": web_results,
        }

    def generate_plan_stream(
        self,
        topic: str,
        requirements: str = "",
        use_local_papers: bool = True,
        use_web_search: bool = True,
        filter_files: List[str] = None,
    ):
        """
        流式生成实验方案（用于 Streamlit 实时显示）

        Yields:
            {"type": "status"/"token"/"done", ...}
        """
        paper_sources = []
        web_results = []
        raw_retrieval = None
        native_sources = []
        retrieval_mode = config.RAGANYTHING_DEFAULT_MODE

        # 1. 检索
        if use_local_papers:
            yield {"type": "status", "content": f"📚 正在使用 LightRAG {retrieval_mode} 模式检索相关论文..."}
            result = self.backend.query(
                question=topic,
                mode=retrieval_mode,
                filter_files=filter_files,
            )
            paper_sources = result.sources
            raw_retrieval = result.raw_retrieval
            native_sources = result.native_sources
            yield {"type": "status", "content": f"📚 找到 {len(paper_sources)} 条论文来源"}

        if use_web_search:
            yield {"type": "status", "content": "🌐 正在搜索学术文献..."}
            try:
                web_results = scholar_search(topic, max_results=config.WEB_SEARCH_MAX_RESULTS)
                yield {"type": "status", "content": f"🌐 找到 {len(web_results)} 条搜索结果"}
            except Exception:
                web_results = []
                yield {"type": "status", "content": "🌐 学术搜索暂时不可用"}

        # 2. 组装
        context = self._build_context(paper_sources, web_results)
        system_prompt = self.prompt_template.format(context=context)

        user_prompt = f"请为以下研究课题设计一个完整的实验方案：\n\n**研究课题：** {topic}"
        if requirements:
            user_prompt += f"\n\n**额外要求：** {requirements}"

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        # 3. 流式生成
        yield {"type": "status", "content": "🧪 正在设计实验方案..."}

        try:
            for event in self.llm.invoke_stream(messages):
                yield event
        except Exception as e:
            yield {"type": "token", "content": f"实验方案生成失败：{e}"}
            yield {"type": "done"}

        yield {
            "type": "done",
            "sources": paper_sources,
            "raw_retrieval": raw_retrieval,
            "native_sources": native_sources,
            "retrieval_mode": retrieval_mode,
            "web_results": web_results,
        }

    def refine_plan(
        self,
        original_plan: str,
        feedback: str,
    ) -> str:
        """
        根据用户反馈优化实验方案

        Args:
            original_plan: 原方案文本
            feedback: 用户的修改意见

        Returns:
            优化后的方案文本
        """
        messages = [
            SystemMessage(content=(
                "你是一个材料/化学领域的实验方案专家。"
                "用户对之前生成的实验方案提出了修改意见，请根据反馈优化方案。"
                "保持方案的结构完整性，只修改用户指出的问题。"
            )),
            HumanMessage(content=(
                f"## 原实验方案\n{original_plan}\n\n"
                f"## 用户修改意见\n{feedback}\n\n"
                "请根据以上修改意见，输出优化后的完整实验方案。"
            )),
        ]

        try:
            return self.llm.invoke(messages)
        except Exception as e:
            return f"方案优化失败：{e}"

    def refine_plan_stream(self, original_plan: str, feedback: str):
        """流式版本的方案优化"""
        messages = [
            SystemMessage(content=(
                "你是一个材料/化学领域的实验方案专家。"
                "用户对之前生成的实验方案提出了修改意见，请根据反馈优化方案。"
                "保持方案的结构完整性，只修改用户指出的问题。"
            )),
            HumanMessage(content=(
                f"## 原实验方案\n{original_plan}\n\n"
                f"## 用户修改意见\n{feedback}\n\n"
                "请根据以上修改意见，输出优化后的完整实验方案。"
            )),
        ]

        try:
            for event in self.llm.invoke_stream(messages):
                yield event
        except Exception as e:
            yield {"type": "token", "content": f"方案优化失败：{e}"}
            yield {"type": "done"}

        yield {"type": "done"}

    def export_plan_to_docx(self, plan_text: str, output_path: str):
        """
        将实验方案导出为 Word 文档

        Args:
            plan_text: 方案的 Markdown 文本
            output_path: 输出文件路径
        """
        from docx import Document
        from docx.shared import Pt

        doc = Document()

        # 简单解析 Markdown 并写入 Word
        lines = plan_text.split("\n")
        for line in lines:
            line = line.rstrip()
            if line.startswith("### "):
                p = doc.add_heading(line[4:], level=3)
            elif line.startswith("## "):
                p = doc.add_heading(line[3:], level=2)
            elif line.startswith("# "):
                p = doc.add_heading(line[2:], level=1)
            elif line.startswith("- "):
                p = doc.add_paragraph(line[2:], style="List Bullet")
            elif line.startswith("| ") and "---" not in line:
                # 简单处理表格行（作为普通文本）
                p = doc.add_paragraph(line)
                p.style.font.size = Pt(10)
            elif line.strip():
                doc.add_paragraph(line)

        doc.save(output_path)

    def _build_context(self, paper_sources: list, web_results: list) -> str:
        """组装参考资料上下文"""
        parts = []

        if paper_sources:
            parts.append("=== 本地论文参考 ===")
            for i, src in enumerate(paper_sources, 1):
                meta = src["metadata"]
                title = meta.get("title", "未知论文")
                page = meta.get("page_num", "?")
                parts.append(f"[论文{i}] 《{title}》第{page}页\n{src['text']}")

        if web_results:
            parts.append("\n=== 网络学术搜索结果 ===")
            for i, r in enumerate(web_results, 1):
                parts.append(
                    f"[网络{i}] {r.get('title', '')}\n"
                    f"链接: {r.get('url', '')}\n"
                    f"{r.get('snippet', '')}"
                )

        return "\n\n".join(parts) if parts else "（未找到相关参考资料，请基于专业知识设计方案）"

    def _load_prompt(self, filename: str) -> str:
        """加载提示词模板"""
        prompt_path = os.path.join(config.BASE_DIR, "prompts", filename)
        if os.path.exists(prompt_path):
            with open(prompt_path, "r", encoding="utf-8") as f:
                return f.read()
        return (
            "你是一个材料/化学领域的实验方案设计专家。\n"
            "参考资料：\n{context}\n"
            "请设计一个完整、可行、有创新性的实验方案。"
        )

    def _extract_reasoning_content(self, response) -> str:
        """兼容部分模型把内容放在 reasoning 字段而非 content 的情况。"""
        additional = getattr(response, "additional_kwargs", {}) or {}
        reasoning = additional.get("reasoning_content") or additional.get("reasoning")
        if isinstance(reasoning, str):
            return reasoning
        return ""
