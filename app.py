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
from modules.paper_processor import get_paper_list
from modules.raganything_engine import RAGAnythingEngine
from modules.rag_engine import RAGEngine
from modules.experiment_planner import ExperimentPlanner

APP_CODE_VERSION = 7

# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=config.PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 全局状态初始化
# ============================================================
@st.cache_resource
def get_knowledge_backend(code_version: int = APP_CODE_VERSION):
    """全局单例：RAG-Anything / LightRAG 后端"""
    return RAGAnythingEngine()

@st.cache_resource
def get_rag_engine(code_version: int = APP_CODE_VERSION):
    """全局单例：RAG 引擎"""
    return RAGEngine(backend=get_knowledge_backend())

@st.cache_resource
def get_experiment_planner(code_version: int = APP_CODE_VERSION):
    """全局单例：实验方案生成器"""
    return ExperimentPlanner(backend=get_knowledge_backend())

# 初始化 session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "current_plan" not in st.session_state:
    st.session_state.current_plan = ""
if "plan_sources" not in st.session_state:
    st.session_state.plan_sources = []
if "plan_raw_retrieval" not in st.session_state:
    st.session_state.plan_raw_retrieval = None
if "plan_native_sources" not in st.session_state:
    st.session_state.plan_native_sources = []


def show_retrieval_debug(raw_retrieval=None, native_sources=None, retrieval_mode=None):
    """Show raw LightRAG/RAG-Anything data without replacing friendly citations."""
    if retrieval_mode:
        st.caption(f"LightRAG 检索模式：`{retrieval_mode}`")
    if raw_retrieval:
        with st.expander("🧩 LightRAG 原始检索结果"):
            st.json(raw_retrieval)
    if native_sources:
        with st.expander("🧬 原生来源对象"):
            st.json(native_sources)

# ============================================================
# 侧边栏导航
# ============================================================
with st.sidebar:
    st.title("🔬 科研辅助系统")
    st.markdown("---")

    page = st.radio(
        "功能选择",
        ["📚 论文知识库", "💬 智能问答", "🧪 实验方案生成"],
        index=1,
    )

    st.markdown("---")

    # 显示系统状态
    st.markdown("### ⚙️ 系统状态")
    try:
        backend = get_knowledge_backend()
        stats = backend.get_stats()
        st.success(f"📊 已索引 **{stats['total_papers']}** 篇论文")
        st.caption(f"后端: {stats['backend']}")
    except Exception as e:
        st.error(f"RAG-Anything 后端连接失败: {e}")

    st.markdown(f"🤖 模型: `{config.LLM_MODEL}`")
    st.markdown(f"🔗 Ollama: `{config.OLLAMA_BASE_URL}`")

    st.markdown("---")
    st.caption("v1.0 | 材料/化学科研助手")


# ============================================================
# 页面1: 论文知识库管理
# ============================================================
if page == "📚 论文知识库":
    st.header("📚 论文知识库管理")
    st.markdown("上传 PDF 论文，系统会通过 RAG-Anything / LightRAG 解析文档、构建知识图谱和检索索引。")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("上传论文")

        uploaded_files = st.file_uploader(
            "拖拽或点击上传 PDF 论文（支持批量上传）",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            if st.button("📥 开始导入", type="primary"):
                backend = get_knowledge_backend()
                progress_bar = st.progress(0)
                status_text = st.empty()

                for i, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"正在处理: {uploaded_file.name} ({i+1}/{len(uploaded_files)})")

                    # 保存上传的文件到 papers 目录
                    save_path = os.path.join(config.PAPERS_DIR, uploaded_file.name)
                    os.makedirs(config.PAPERS_DIR, exist_ok=True)
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    # 处理论文
                    try:
                        result = backend.index_paper(save_path)
                        elapsed = result.get("elapsed_seconds", 0)
                        status_text.text(f"✅ {uploaded_file.name}: 已完成多模态索引，用时 {elapsed:.1f}s")
                    except Exception as e:
                        status_text.text(f"❌ {uploaded_file.name}: {e}")

                    progress_bar.progress((i + 1) / len(uploaded_files))

                st.success(f"✅ 全部完成！共处理 {len(uploaded_files)} 个文件")
                st.rerun()

    with col2:
        st.subheader("数据库统计")
        try:
            backend = get_knowledge_backend()
            stats = backend.get_stats()
            st.metric("📄 论文数量", stats["total_papers"])
            st.metric("🧠 后端文件数", stats["total_nodes"])
        except Exception:
            st.warning("无法获取统计信息")

    # 已导入论文列表
    st.markdown("---")
    st.subheader("已导入的论文")

    papers = get_paper_list()
    if papers:
        for paper in papers:
            col_a, col_b, col_c, col_d = st.columns([4, 1, 1, 1])
            with col_a:
                st.text(f"📄 {paper['title']}")
            with col_b:
                st.text(f"{paper['pages']}页")
            with col_c:
                st.text(f"{paper['size_mb']}MB")
            with col_d:
                if st.button("🗑️", key=f"del_{paper['file_name']}"):
                    backend = get_knowledge_backend()
                    backend.delete_document(paper["file_name"])
                    # 删除文件
                    file_path = os.path.join(config.PAPERS_DIR, paper["file_name"])
                    if os.path.exists(file_path):
                        os.remove(file_path)
                    st.success(f"已删除: {paper['file_name']}")
                    st.rerun()
    else:
        st.info("📭 还没有导入论文，请在上方上传 PDF 文件。")

    # 批量重建索引
    st.markdown("---")
    col_rebuild, col_clear = st.columns(2)
    with col_rebuild:
        if st.button("🔄 重建全部索引"):
            backend = get_knowledge_backend()
            backend.clear_all()
            papers_dir = config.PAPERS_DIR
            if os.path.exists(papers_dir):
                pdf_files = [f for f in os.listdir(papers_dir) if f.lower().endswith(".pdf")]
                progress = st.progress(0)
                for i, pdf_file in enumerate(pdf_files):
                    path = os.path.join(papers_dir, pdf_file)
                    try:
                        backend.index_paper(path)
                    except Exception as e:
                        st.warning(f"{pdf_file} 索引失败: {e}")
                    progress.progress((i + 1) / max(len(pdf_files), 1))
                st.success("索引重建完成！")
                st.rerun()

    with col_clear:
        if st.button("⚠️ 清空数据库", type="secondary"):
            backend = get_knowledge_backend()
            backend.clear_all()
            st.warning("数据库已清空")
            st.rerun()


# ============================================================
# 页面2: 智能问答
# ============================================================
elif page == "💬 智能问答":
    st.header("💬 智能问答")

    context_count = len(st.session_state.chat_history)
    col_context_info, col_clear_context = st.columns([4, 1])
    with col_context_info:
        if context_count:
            st.caption(f"当前上下文：{context_count} 条历史消息会参与后续回答。")
        else:
            st.caption("当前上下文为空，下一次提问会作为新对话开始。")
    with col_clear_context:
        if st.button(
            "🧹 清除上下文",
            disabled=context_count == 0,
            use_container_width=True,
            help="清空聊天历史，避免旧问题和旧回答继续影响模型。",
        ):
            st.session_state.chat_history = []
            st.success("上下文已清除。")
            st.rerun()

    # 问答设置
    with st.expander("⚙️ 问答设置", expanded=False):
        source_mode = st.radio(
            "数据来源",
            ["both", "papers", "web"],
            index=1,
            format_func=lambda x: {
                "both": "📚+🌐 论文+网络",
                "papers": "📚 仅本地论文（推荐）",
                "web": "🌐 仅网络搜索",
            }[x],
            horizontal=True,
        )

        # 论文过滤
        papers = get_paper_list()
        paper_names = [p["file_name"] for p in papers]
        selected_papers = st.multiselect(
            "只参考特定论文（不选则检索全部）",
            paper_names,
        )

        retrieval_mode = st.selectbox(
            "LightRAG 检索模式",
            ["hybrid", "local", "global", "naive"],
            index=0,
            help="hybrid 综合实体关系图和向量索引；local 偏局部实体邻域；global 偏全局关系；naive 更接近普通向量检索。",
        )

    # 显示聊天历史
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # 显示引用来源
            if msg["role"] == "assistant" and "sources" in msg:
                if msg["sources"]:
                    with st.expander("📎 引用来源"):
                        for src in msg["sources"]:
                            meta = src["metadata"]
                            st.markdown(
                                f"- **{meta.get('title', '未知')}** 第{meta.get('page_num', '?')}页 "
                                f"(相关度: {src.get('score', 0):.2f})"
                            )
                if msg.get("web_results"):
                    with st.expander("🌐 网络来源"):
                        for wr in msg["web_results"]:
                            st.markdown(f"- [{wr['title']}]({wr['url']})")
                show_retrieval_debug(
                    raw_retrieval=msg.get("raw_retrieval"),
                    native_sources=msg.get("native_sources"),
                    retrieval_mode=msg.get("retrieval_mode"),
                )

    # 用户输入
    if prompt := st.chat_input("输入你的问题..."):
        # 显示用户消息
        with st.chat_message("user"):
            st.markdown(prompt)

        st.session_state.chat_history.append({"role": "user", "content": prompt})

        # 生成回答（流式）
        with st.chat_message("assistant"):
            rag = get_rag_engine()
            status_placeholder = st.empty()
            thinking_expander_placeholder = st.empty()
            message_placeholder = st.empty()
            full_response = ""
            full_thinking = ""
            sources = []
            web_results = []
            raw_retrieval = None
            native_sources = []
            used_retrieval_mode = None

            filter_files = selected_papers if selected_papers else None

            try:
                for event in rag.chat_stream(
                    question=prompt,
                    chat_history=st.session_state.chat_history[:-1],
                    source_mode=source_mode,
                    filter_files=filter_files,
                    retrieval_mode=retrieval_mode,
                ):
                    if event["type"] == "status":
                        status_placeholder.markdown(f"*{event['content']}*")
                    elif event["type"] == "thinking":
                        full_thinking += event["content"]
                        with thinking_expander_placeholder.expander("💭 思考过程", expanded=True):
                            st.markdown(full_thinking + "▌")
                        status_placeholder.empty()
                    elif event["type"] == "token":
                        full_response += event["content"]
                        message_placeholder.markdown(full_response + "▌")
                        if full_thinking:
                            with thinking_expander_placeholder.expander("💭 思考过程", expanded=False):
                                st.markdown(full_thinking)
                        status_placeholder.empty()
                    elif event["type"] == "done":
                        if event.get("sources"):
                            sources = event["sources"]
                        if event.get("web_results"):
                            web_results = event["web_results"]
                        if event.get("raw_retrieval"):
                            raw_retrieval = event["raw_retrieval"]
                        if event.get("native_sources"):
                            native_sources = event["native_sources"]
                        if event.get("retrieval_mode"):
                            used_retrieval_mode = event["retrieval_mode"]
            except Exception as e:
                if full_response:
                    full_response += f"\n\n[生成中断：{e}]"
                else:
                    full_response = f"回答生成过程中断：{e}"

            if not full_response:
                full_response = "没有生成出内容，请再试一次。"

            status_placeholder.empty()
            if full_thinking:
                with thinking_expander_placeholder.expander("💭 思考过程", expanded=False):
                    st.markdown(full_thinking)
            message_placeholder.markdown(full_response)

            # 显示引用
            if sources:
                with st.expander("📎 引用来源"):
                    for src in sources:
                        meta = src["metadata"]
                        st.markdown(
                            f"- **{meta.get('title', '未知')}** 第{meta.get('page_num', '?')}页 "
                            f"(相关度: {src.get('score', 0):.2f})"
                        )
            if web_results:
                with st.expander("🌐 网络来源"):
                    for wr in web_results:
                        st.markdown(f"- [{wr.get('title', '')}]({wr.get('url', '')})")
            show_retrieval_debug(
                raw_retrieval=raw_retrieval,
                native_sources=native_sources,
                retrieval_mode=used_retrieval_mode,
            )

        # 保存到历史
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources,
            "raw_retrieval": raw_retrieval,
            "native_sources": native_sources,
            "retrieval_mode": used_retrieval_mode,
            "web_results": web_results,
        })

    # 清空对话按钮
    if st.session_state.chat_history:
        if st.button("🧹 清除上下文并清空当前对话"):
            st.session_state.chat_history = []
            st.rerun()


# ============================================================
# 页面3: 实验方案生成
# ============================================================
elif page == "🧪 实验方案生成":
    st.header("🧪 实验方案生成")
    st.markdown("输入你的研究课题，AI 将基于论文和网络文献为你设计一个完整的实验方案。")

    # 输入区域
    topic = st.text_area(
        "🔬 研究课题/方向",
        placeholder="例如：基于MXene/g-C3N4异质结的光催化分解水制氢研究",
        height=80,
    )

    requirements = st.text_area(
        "📋 额外要求（可选）",
        placeholder="例如：实验室有水热釜、管式炉，没有CVD设备；希望用光催化方向；目标期刊二区以上",
        height=80,
    )

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        use_local = st.checkbox("📚 参考本地论文", value=True)
    with col_opt2:
        use_web = st.checkbox("🌐 搜索网络文献", value=True)

    # 论文选择
    papers = get_paper_list()
    paper_names = [p["file_name"] for p in papers]
    selected_papers = st.multiselect(
        "选择参考论文（不选则检索全部）",
        paper_names,
    )

    # 生成按钮
    if st.button("🚀 生成实验方案", type="primary", disabled=not topic):
        planner = get_experiment_planner()

        status_placeholder = st.empty()
        thinking_placeholder = st.empty()
        plan_container = st.empty()
        full_plan = ""
        full_thinking = ""
        sources = []
        web_results = []
        raw_retrieval = None
        native_sources = []
        used_retrieval_mode = None

        filter_files = selected_papers if selected_papers else None

        try:
            for event in planner.generate_plan_stream(
                topic=topic,
                requirements=requirements,
                use_local_papers=use_local,
                use_web_search=use_web,
                filter_files=filter_files,
            ):
                if event["type"] == "status":
                    status_placeholder.markdown(f"*{event['content']}*")
                elif event["type"] == "thinking":
                    full_thinking += event["content"]
                    with thinking_placeholder.expander("💭 思考过程", expanded=True):
                        st.markdown(full_thinking + "▌")
                    status_placeholder.empty()
                elif event["type"] == "token":
                    full_plan += event["content"]
                    plan_container.markdown(full_plan + "▌")
                    if full_thinking:
                        with thinking_placeholder.expander("💭 思考过程", expanded=False):
                            st.markdown(full_thinking)
                    status_placeholder.empty()
                elif event["type"] == "done":
                    if event.get("sources"):
                        sources = event["sources"]
                    if event.get("web_results"):
                        web_results = event["web_results"]
                    if event.get("raw_retrieval"):
                        raw_retrieval = event["raw_retrieval"]
                    if event.get("native_sources"):
                        native_sources = event["native_sources"]
                    if event.get("retrieval_mode"):
                        used_retrieval_mode = event["retrieval_mode"]
        except Exception as e:
            if full_plan:
                full_plan += f"\n\n[生成中断：{e}]"
            else:
                full_plan = f"方案生成过程中断：{e}"

        if not full_plan:
            full_plan = "没有生成出内容，请再试一次。"

        status_placeholder.empty()
        if full_thinking:
            with thinking_placeholder.expander("💭 思考过程", expanded=False):
                st.markdown(full_thinking)
        plan_container.markdown(full_plan)

        # 保存方案到 session state
        st.session_state.current_plan = full_plan
        st.session_state.plan_sources = sources
        st.session_state.plan_raw_retrieval = raw_retrieval
        st.session_state.plan_native_sources = native_sources

        # 显示参考来源
        if sources:
            with st.expander("📎 参考论文"):
                for src in sources:
                    meta = src["metadata"]
                    st.markdown(
                        f"- **{meta.get('title', '未知')}** 第{meta.get('page_num', '?')}页"
                    )
        if web_results:
            with st.expander("🌐 网络来源"):
                for wr in web_results:
                    st.markdown(f"- [{wr.get('title', '')}]({wr.get('url', '')})")
        show_retrieval_debug(
            raw_retrieval=raw_retrieval,
            native_sources=native_sources,
            retrieval_mode=used_retrieval_mode,
        )

    # 方案优化和导出
    if st.session_state.current_plan:
        st.markdown("---")
        show_retrieval_debug(
            raw_retrieval=st.session_state.get("plan_raw_retrieval"),
            native_sources=st.session_state.get("plan_native_sources"),
        )
        st.subheader("✏️ 优化方案")

        feedback = st.text_area(
            "输入你的修改意见",
            placeholder="例如：把水热温度改为180°C；增加XPS表征；对照组需要加入纯g-C3N4",
            height=80,
        )

        col_refine, col_export = st.columns(2)

        with col_refine:
            if st.button("🔄 根据意见优化", disabled=not feedback):
                planner = get_experiment_planner()
                refine_thinking_placeholder = st.empty()
                plan_container = st.empty()
                refined = ""
                refine_thinking = ""

                try:
                    for event in planner.refine_plan_stream(
                        original_plan=st.session_state.current_plan,
                        feedback=feedback,
                    ):
                        if event["type"] == "thinking":
                            refine_thinking += event["content"]
                            with refine_thinking_placeholder.expander("💭 思考过程", expanded=True):
                                st.markdown(refine_thinking + "▌")
                        elif event["type"] == "token":
                            refined += event["content"]
                            plan_container.markdown(refined + "▌")
                            if refine_thinking:
                                with refine_thinking_placeholder.expander("💭 思考过程", expanded=False):
                                    st.markdown(refine_thinking)
                        elif event["type"] == "done":
                            pass
                except Exception as e:
                    if refined:
                        refined += f"\n\n[生成中断：{e}]"
                    else:
                        refined = f"优化过程中断：{e}"

                if not refined:
                    refined = "没有生成出内容，请再试一次。"

                if refine_thinking:
                    with refine_thinking_placeholder.expander("💭 思考过程", expanded=False):
                        st.markdown(refine_thinking)
                plan_container.markdown(refined)
                st.session_state.current_plan = refined

        with col_export:
            if st.button("📄 导出为 Word"):
                planner = get_experiment_planner()
                output_path = os.path.join(config.BASE_DIR, "data", "实验方案.docx")
                try:
                    planner.export_plan_to_docx(st.session_state.current_plan, output_path)
                    with open(output_path, "rb") as f:
                        st.download_button(
                            label="⬇️ 下载 Word 文件",
                            data=f.read(),
                            file_name="实验方案.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        )
                except Exception as e:
                    st.error(f"导出失败: {e}")
