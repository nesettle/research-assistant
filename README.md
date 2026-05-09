# Research Assistant

本项目是一个本地化科研辅助系统，面向论文知识库问答和实验方案生成。系统使用 RAG 流程把本地 PDF 论文解析、切块、向量化并存入 ChromaDB，再调用本地 Ollama 模型生成带来源引用的回答。

## 功能

- PDF 论文上传、解析、文本切块与向量化入库
- 基于本地论文库的 RAG 智能问答
- 可选网络搜索补充信息
- 实验方案生成与 Word 导出
- 本地运行，论文数据不上传云端

## 技术栈

- Web UI: Streamlit
- LLM: Ollama + `qwen3:4b`
- Embedding: `qwen3-embedding:0.6b`
- Vector DB: ChromaDB
- PDF parsing: PyMuPDF
- Web search: DuckDuckGo

## 启动

先安装依赖：

```powershell
pip install -r requirements.txt
```

启动 Ollama 并拉取模型：

```powershell
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b
```

启动应用：

```powershell
streamlit run app.py --server.port 8502
```

浏览器打开：

```text
http://localhost:8502
```

## 说明

仓库不包含本地论文 PDF、ChromaDB 向量库、日志文件和导出的文档。这些内容会在本地运行时自动生成或由用户自行上传。
