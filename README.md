# Research Assistant

本项目是一个本地化科研辅助系统，面向论文知识库问答和实验方案生成。当前版本使用 **RAG-Anything + LightRAG + MinerU** 作为唯一 RAG 后端，支持 PDF 文献解析、多模态内容处理、知识图谱/向量混合检索和本地 Ollama 模型生成。

## 功能

- PDF 论文上传、MinerU 多模态解析和 LightRAG 索引
- 基于本地论文库的智能问答，支持 `hybrid / local / global / naive` 检索模式
- 保留简洁引用来源，同时可展开查看 RAG-Anything / LightRAG 原生返回结构
- 可选网络搜索补充信息
- 实验方案生成与 Word 导出
- 本地运行，论文数据不上传云端

## 技术栈

| 组件 | 选型 | 作用 |
| --- | --- | --- |
| Web UI | Streamlit | 前端页面 |
| RAG 后端 | RAG-Anything + LightRAG | 多模态 RAG、知识图谱和向量检索 |
| 文档解析 | MinerU | PDF 文本、图片、表格、公式解析 |
| 对话模型 | Ollama `qwen3:4b` | 问答和方案生成 |
| 向量模型 | Ollama `qwen3-embedding:0.6b` | 文本 embedding |
| 视觉模型 | Ollama `qwen2.5vl:7b` | 图像/图表描述 |
| 网络搜索 | DuckDuckGo Search | 补充网络信息 |

## 首次部署

推荐环境是 **Windows + WSL2 Ubuntu + Windows 侧 Ollama**。本项目当前启动脚本按这个环境编写：Ollama 在 Windows 运行，Streamlit 和 RAG-Anything/MinerU 在 WSL 中运行。

### 1. 克隆仓库

```powershell
git clone https://github.com/nesettle/research-assistant.git
cd research-assistant
```

### 2. 安装 Ollama 模型

先安装 Ollama，然后在 Windows PowerShell 中拉取模型：

```powershell
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b
ollama pull qwen2.5vl:7b
```

本项目默认使用 `11435` 端口启动 Ollama，避免和系统托盘版默认 `11434` 冲突：

```powershell
.\start_ollama_11435.ps1
```

### 3. 准备 WSL Python 环境

在 WSL Ubuntu 中执行：

```bash
python3 -m venv ~/.venvs/research-assistant
source ~/.venvs/research-assistant/bin/activate
cd /mnt/c/Users/lbwnb/research-assistant
pip install --upgrade pip
pip install -r requirements.txt
```

如果项目不在 `C:\Users\lbwnb\research-assistant`，需要修改 `start_streamlit_wsl.ps1` 里的：

```powershell
$ProjectDir = "/mnt/c/Users/lbwnb/research-assistant"
$OllamaUrl = "http://172.17.16.1:11435"
```

其中 `$OllamaUrl` 应改为 WSL 能访问到的 Windows 侧 Ollama 地址。

### 4. 启动前端

在 Windows PowerShell 中执行：

```powershell
.\start_streamlit_wsl.ps1
```

浏览器打开：

```text
http://localhost:8502
```

日志位置：

```bash
/tmp/research-assistant-streamlit.log
```

实时查看日志：

```powershell
wsl -e bash -lc "tail -f /tmp/research-assistant-streamlit.log"
```

## 第一次导入论文需要注意

- 第一次使用 MinerU `hybrid-auto-engine` 会下载和加载模型，时间较长。
- 当前配置偏向高质量解析，索引速度会明显慢于传统纯文本 RAG。
- PDF 会放在 `data/papers/`，LightRAG 数据会写入 `data/lightrag_db/`，MinerU 输出会写入 `data/raganything_output/`。
- `data/`、日志、缓存和本地论文不会提交到 GitHub。
- 如果更改 embedding 模型、MinerU 解析方式、chunk 参数，需要重新索引论文。

## 常用参数

主要配置在 `config.py`：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `LLM_MODEL` | `qwen3:4b` | 对话模型 |
| `EMBEDDING_MODEL` | `qwen3-embedding:0.6b` | 向量化模型 |
| `LIGHTRAG_VISION_MODEL` | `qwen2.5vl:7b` | 视觉模型 |
| `LLM_NUM_CTX` | `32768` | 上下文窗口 |
| `LLM_NUM_PREDICT` | `8192` | 最大输出 token |
| `RETRIEVAL_TOP_K` | `8` | 检索返回数量 |
| `MAX_RAG_CONTEXT_CHARS` | `8000` | 塞入 prompt 的参考资料字符上限 |
| `CHUNK_SIZE` | `800` | chunk 大小 |
| `CHUNK_OVERLAP` | `200` | chunk 重叠 |
| `RAGANYTHING_MINERU_BACKEND` | `hybrid-auto-engine` | MinerU 后端 |
| `RAGANYTHING_DEFAULT_MODE` | `hybrid` | 默认 LightRAG 检索模式 |

## 项目启动快捷命令

```powershell
cd C:\Users\lbwnb\research-assistant
.\start_ollama_11435.ps1
.\start_streamlit_wsl.ps1
```

## 说明

仓库不包含本地论文 PDF、LightRAG 数据库、MinerU 输出、日志文件、虚拟环境和导出的文档。这些内容会在本地运行时自动生成或由用户自行上传。
