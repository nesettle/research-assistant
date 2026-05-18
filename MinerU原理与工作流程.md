# MinerU 原理与工作流程说明

生成时间：2026-05-19  
适用背景：本项目正在使用 RAG-Anything / LightRAG，并由 MinerU 负责论文 PDF 的多模态解析。

## 1. MinerU 是什么

MinerU 是 OpenDataLab 开源的文档解析工具，目标是把 PDF、图片、DOCX、PPTX、XLSX 等复杂文档转成适合大模型、RAG 和智能体系统使用的 Markdown / JSON / 中间结构化数据。

它不是普通的“PDF 读文本工具”。普通 PDF 提取工具通常只能拿到文字流，容易丢失双栏阅读顺序、表格结构、公式、图片位置和图注关系。MinerU 的定位更接近“文档理解前处理引擎”，它会尝试恢复论文的语义结构。

官方 README 中列出的核心能力包括：

- 支持 PDF、图片、DOCX、PPTX、XLSX。
- 去除页眉、页脚、页码、脚注等干扰信息。
- 按人类阅读顺序输出文本，支持单栏、多栏和复杂布局。
- 保留标题、段落、列表等文档结构。
- 提取图片、图片描述、表格、表格标题和脚注。
- 将公式识别为 LaTeX。
- 将表格识别为 HTML。
- 自动检测扫描版 PDF 和乱码 PDF 并启用 OCR。
- OCR 支持 109 种语言。
- 输出 Markdown、JSON、可视化调试文件和中间格式。

官方仓库：<https://github.com/opendatalab/MinerU>

## 2. MinerU 在 RAG 系统中的位置

在当前科研辅助系统中，MinerU 位于 RAG-Anything 的最前端，作用是把 PDF 论文变成结构化内容，再交给 RAG-Anything / LightRAG 建索引。

```mermaid
flowchart TD
    A["PDF 论文"] --> B["MinerU 文档解析"]
    B --> C["结构化内容 content_list / middle_json / Markdown"]
    C --> D["RAG-Anything 多模态内容组织"]
    D --> E["LightRAG 文本块切分"]
    D --> F["LightRAG 实体/关系抽取"]
    E --> G["向量索引"]
    F --> H["知识图谱"]
    G --> I["问答检索"]
    H --> I
```

也就是说：

- MinerU 负责“把论文拆明白”。
- RAG-Anything 负责“把多模态内容接到 RAG 流程里”。
- LightRAG 负责“向量索引 + 知识图谱检索”。

## 3. MinerU 为什么需要下载模型

MinerU 需要处理的是论文 PDF，而 PDF 本质上只是排版后的页面，不天然告诉程序哪些是标题、正文、图、表、公式、图注或参考文献。因此 MinerU 需要一组模型来完成文档理解任务。

它下载的模型可能包括几类：

### 3.1 版面分析模型

用于判断页面中不同区域的类型，例如：

- 标题
- 正文
- 图
- 表格
- 公式
- 图注
- 表注
- 页眉页脚
- 页码
- 参考文献

这一步决定后续 RAG 能不能拿到干净、顺序正确的文本。

### 3.2 OCR 相关模型

用于识别扫描版 PDF、图片中的文字、图表坐标轴文字、表格截图中的文字等。官方说明 MinerU 可以自动检测扫描版 PDF 并启用 OCR。

### 3.3 表格识别模型

用于判断表格区域、行列结构、单元格内容，并尽量输出成 HTML 或结构化 JSON。对科研论文来说，这一步对实验参数、性能指标和对比表非常关键。

### 3.4 公式识别模型

用于识别行内公式、独立公式、上下标、特殊符号，并转换成 LaTeX。对材料、化学、电化学论文来说，公式和符号识别能减少语义丢失。

### 3.5 VLM / 多模态解析模型

在 VLM 或 hybrid 后端中，MinerU 会使用视觉语言模型参与页面理解。官方 README 提到当前主 VLM 模型已升级到 `MinerU2.5-Pro-2604-1.2B`。在 VLM 路线下，它更接近端到端地理解页面图像，而不是只靠传统 OCR 和小模型组合。

所以你在日志中看到：

```text
Fetching 13 files
Using transformers as the inference engine for VLM
```

意思是 MinerU 正在下载并加载它自己的文档解析模型。它不是在下载 Ollama 的 `qwen2.5vl:7b`，也不会自动复用 Ollama 模型。

## 4. MinerU 的主要后端模式

MinerU 官方文档把后端大致分成三类：`pipeline`、`*-auto-engine`、`*-http-client`。其中 `*` 可以是 `vlm` 或 `hybrid`。

### 4.1 pipeline 后端

命令示例：

```bash
mineru -p input.pdf -o output_dir -b pipeline
```

特点：

- 兼容性最好。
- 支持 CPU 环境。
- 主要使用一系列专门模型和规则模块处理版面、OCR、公式、表格。
- 官方 README 中建议设备不满足 GPU 加速要求时，可以指定 `pipeline`。
- 相比 VLM/hybrid，高精度图像语义理解弱一些，但稳定、可控、资源要求低。

从源码结构看，pipeline 后端会：

- 用 `pypdfium2` 打开 PDF。
- 判断是否需要 OCR。
- 将 PDF 页面渲染成图像。
- 按 processing window 分批处理页面。
- 使用 `MineruPipelineModel` 和 `BatchAnalyze` 完成版面、OCR、表格、公式等分析。
- 把结果转换为统一的 `middle_json`。

### 4.2 vlm-auto-engine 后端

命令示例：

```bash
mineru -p input.pdf -o output_dir -b vlm-auto-engine
```

特点：

- 走视觉语言模型路线。
- 对复杂版面、图文混排、非常规布局可能更强。
- 资源要求高，官方文档中 `*-auto-engine` 不支持纯 CPU，最低显存要求约 8GB。
- 可使用 transformers、vLLM、LMDeploy、mlx 等推理引擎。

源码中 VLM 后端通过 `MinerUClient` 抽象不同推理引擎，并用 `ModelSingleton` 缓存模型实例，避免每次解析都重新加载大模型。

### 4.3 hybrid-auto-engine 后端

命令示例：

```bash
mineru -p input.pdf -o output_dir -b hybrid-auto-engine
```

特点：

- 当前默认高精度路线。
- 结合 pipeline 的传统结构化能力和 VLM 的页面理解能力。
- 目标是在低幻觉、较好结构恢复和复杂页面理解之间取得平衡。
- 对本项目最有吸引力，因为科研论文包含表格、公式、图注、图像和复杂双栏结构。

在我们的项目中，如果你坚持“按 MinerU 本身的来”，当前配置就是：

```python
RAGANYTHING_MINERU_BACKEND = "hybrid-auto-engine"
```

这意味着第一次索引会非常慢，因为它要下载并加载高精度解析模型。

### 4.4 http-client 后端

命令示例：

```bash
mineru -p input.pdf -o output_dir -b hybrid-http-client -u http://server:port
```

特点：

- 本机只做轻量客户端。
- 重的 VLM 推理交给远程 OpenAI-compatible 服务或专门的推理服务器。
- 官方文档说明 `vlm-http-client` 不需要本地 torch，`hybrid-http-client` 仍需要本地 pipeline 依赖和少量本地计算。
- 适合以后把视觉模型放到双 3090 Linux 主机上，本机只提交解析任务。

## 5. 一次 MinerU PDF 解析的完整流程

以下以当前项目里的调用为例：

```bash
mineru -p paper.pdf -o output_dir -m auto -b hybrid-auto-engine -l en
```

完整流程大致如下。

### 5.1 CLI 接收任务

`mineru` 命令接收输入文件和输出目录。官方使用文档说明：

- `-p / --path` 是输入路径，可以是 PDF、图片、Office 文件或目录。
- `-o / --output` 是输出目录。
- 如果不提供 `--api-url`，CLI 会自动启动一个临时本地 `mineru-api` 服务。
- 如果提供 `--api-url`，CLI 会连接已有本地或远程 FastAPI 服务。

这解释了你日志里的：

```text
Started local mineru-api at http://127.0.0.1:49231
Uvicorn running on http://127.0.0.1:49231
```

MinerU CLI 实际上启动了一个本地 FastAPI 解析服务，然后把当前 PDF 作为任务提交进去。

### 5.2 判断文件类型和解析方式

MinerU 根据输入扩展名选择 PDF、图片、DOCX、PPTX、XLSX 等不同解析路径。对 PDF 来说，还会根据 `-m auto/txt/ocr` 决定：

- `auto`：自动判断是否需要 OCR。
- `txt`：偏向文本提取。
- `ocr`：强制 OCR。

科研 PDF 如果是可复制文本，`auto` 通常会减少 OCR；如果是扫描件或乱码 PDF，则会启用 OCR。

### 5.3 启动后端模型

根据 `-b` 选择后端：

- `pipeline`：加载版面/OCR/表格/公式相关模型。
- `vlm-auto-engine`：加载 VLM 模型。
- `hybrid-auto-engine`：加载 pipeline + VLM 相关组件。
- `*-http-client`：连接远程 VLM 服务。

这一步最耗时，尤其是第一次运行：

- 要下载模型文件。
- 要初始化 PyTorch/Transformers/vLLM/LMDeploy 等推理环境。
- 要把模型加载到 GPU 或 CPU。

你的日志里：

```text
Fetching 13 files
get transformers predictor cost: 441.37s
gpu_memory: 1 GB
```

说明 MinerU 正在本机加载 transformers VLM 后端，而且在 WSL 中检测到可用显存很低，所以速度会非常慢。

### 5.4 页面渲染和分批处理

MinerU 会把 PDF 页面渲染成图像，然后按窗口分批处理。官方更新日志提到它优化了 sliding window 机制，以降低长文档解析的峰值内存占用。

在日志中你会看到类似：

```text
Hybrid processing-window run. page_count=9, window_size=64
Layout Preparation: 100%
```

这表示它正在按窗口处理页面。对几十页、上百页论文来说，窗口机制可以避免一次性把全部页面塞进模型。

### 5.5 版面、文本、表格、公式和图片解析

不同后端内部实现不同，但目标输出是类似的：

- 页面级信息
- block 级结构
- line 级结构
- span 级结构
- 文本内容
- 图像路径
- 表格内容
- 公式内容
- bbox 坐标
- 页码
- 阅读顺序

官方输出格式文档中提到，`middle.json` 会包含页面信息、块结构、行和 span 结构；内容类型包括 text、image、table、chart、equation 等。

### 5.6 生成输出文件

执行完成后，MinerU 会生成多种文件。官方输出文档把它们分成两类：

#### 可视化调试文件

- `layout.pdf`：显示版面分析框和阅读顺序。
- `span.pdf`：显示更细粒度的文本/公式/span 识别结果。

用途是人工检查解析质量，例如判断双栏顺序是否正确、图表区域是否识别准确。

#### 结构化数据文件

常见包括：

- `model.json`：模型推理结果。
- `middle.json`：中间结构化结果，保留页面、block、line、span 层级。
- `content_list.json`：面向下游使用的内容列表。
- Markdown 文件：更适合直接给 RAG 或人阅读。
- 图片目录：保存从 PDF 中裁剪出的图片、图表等资源。

在 RAG-Anything 中，最关键的是 `content_list` 这类结构化结果，因为它会被进一步拆成文本块、多模态条目和索引内容。

## 6. MinerU 输出结构怎么理解

MinerU 输出不是简单的一大段文本，而是分层结构。

### 6.1 页面层

记录每一页的信息，例如页码、尺寸、页面内的内容块。

### 6.2 块层

块可以是：

- `text`
- `title`
- `image`
- `chart`
- `table`
- `equation`
- `list`
- `header`
- `footer`
- `page_number`
- `page_footnote`

这让 RAG 系统可以知道某段内容来自正文、表格、公式还是图注。

### 6.3 行和 span 层

行表示一行文本或内容，span 是更细粒度的元素，例如：

- 普通文字
- 行内公式
- 独立公式
- 图片
- 表格

这对恢复科学论文中的公式、上下标、图表标题很重要。

### 6.4 bbox 坐标

很多结构都会带有 `bbox`，即 `[x0, y0, x1, y1]` 坐标。它可以用于：

- 回溯内容在原 PDF 的位置。
- 生成可视化调试图。
- 将回答引用定位到页面区域。
- 后续做图表级问答或页面截图展示。

## 7. MinerU 与 qwen2.5vl 的关系

这里容易混淆，需要分清楚：

### 7.1 MinerU 自己的解析模型

MinerU 下载的模型是用于文档解析的，例如版面分析、OCR、公式、表格、VLM 页面理解。它们由 MinerU 的 Python/Transformers/vLLM/LMDeploy 等后端直接使用。

这些模型不在 Ollama 里，也不会自动复用本地 `qwen2.5vl:7b`。

### 7.2 我们项目里的 qwen2.5vl

当前项目配置：

```python
LIGHTRAG_VISION_MODEL = "qwen2.5vl:7b"
```

这个模型是通过 Ollama 调用的，主要用于 RAG-Anything 的 `vision_model_func`，也就是“给一张图和问题，让 VLM 解释图像内容”。

### 7.3 二者分工

```text
MinerU 解析模型：找到图在哪里、表在哪里、公式在哪里，把 PDF 拆成结构化内容
qwen2.5vl：理解某张图/图表/示意图表达了什么科学含义
```

所以 MinerU 不是 qwen2.5vl 的替代品；qwen2.5vl 也不是 MinerU 解析流程的默认替代品。

## 8. MinerU 在当前电脑上为什么慢

当前电脑是 Windows + WSL2 + AMD RX 6750 GRE。Windows 侧 Ollama 可以通过 Vulkan 使用 AMD GPU，但 WSL 里的 MinerU/PyTorch/Transformers 不是走 Vulkan，而主要依赖 CUDA、ROCm、MPS 或 CPU。

因此：

- Ollama 能用 AMD GPU，不代表 WSL 里的 PyTorch 能用 AMD GPU。
- MinerU 在 WSL 中检测到的 GPU 显存可能很低。
- 日志里的 `gpu_memory: 1 GB` 说明 MinerU 当前没有正常拿到你的 12GB AMD 显存。
- 所以本地 high-accuracy hybrid 解析会非常慢。

官方 README 也明确给出了后端资源差异：pipeline 兼容性更好并支持纯 CPU；`*-auto-engine` 精度更高但硬件要求更高；`*-http-client` 适合把 VLM 推理交给远程 OpenAI-compatible 服务。

## 9. 对当前项目的建议

你现在决定“按 MinerU 本身的来”，也就是继续使用：

```python
RAGANYTHING_MINERU_BACKEND = "hybrid-auto-engine"
```

这意味着：

- 第一次索引会下载很多模型文件。
- 第一篇论文会特别慢，因为模型下载和初始化都发生在第一篇。
- 后续论文会复用缓存，速度会有所改善，但在当前 WSL + AMD 环境下仍可能偏慢。
- 20 篇论文全量索引可能需要很长时间。

如果目标是最高解析质量，这个选择是合理的。

如果目标是快速可用，可以临时切成：

```python
RAGANYTHING_MINERU_BACKEND = "pipeline"
```

如果未来迁移到双 3090 Linux 主机，更推荐：

- 使用 `hybrid-auto-engine` 本地跑。
- 或部署 VLM 服务，然后用 `hybrid-http-client`。
- 将 MinerU 解析结果缓存下来，避免重复解析同一批 PDF。

## 10. 与本项目 RAG-Anything / LightRAG 的完整链路

当前系统最终链路是：

```mermaid
flowchart TD
    A["用户上传 PDF"] --> B["RAGAnythingEngine.index_paper"]
    B --> C["RAG-Anything process_document_complete"]
    C --> D["MinerU 解析 PDF"]
    D --> E["content_list / multimodal items"]
    E --> F["RAG-Anything 分离文本与多模态内容"]
    F --> G["LightRAG 文本切块"]
    G --> H["Embedding: qwen3-embedding:0.6b"]
    H --> I["向量索引"]
    F --> J["LLM 抽取实体和关系: qwen3:4b"]
    J --> K["知识图谱"]
    I --> L["hybrid 检索"]
    K --> L
    L --> M["回答生成"]
```

这里需要注意：

- MinerU 负责文档解析。
- qwen3-embedding 负责文本向量化。
- qwen3:4b 负责 LightRAG 的实体/关系抽取和回答生成。
- qwen2.5vl:7b 可用于 RAG-Anything 的视觉理解函数，但不是 MinerU 默认解析模型。

## 11. 参考来源

- MinerU GitHub 仓库 README：<https://github.com/opendatalab/MinerU>
- MinerU Quick Usage 文档：<https://github.com/opendatalab/MinerU/blob/master/docs/en/usage/quick_usage.md>
- MinerU 输出文件格式文档：<https://opendatalab.github.io/MinerU/reference/output_files/>
- MinerU pipeline 后端源码：<https://github.com/opendatalab/MinerU/blob/master/mineru/backend/pipeline/pipeline_analyze.py>
- MinerU VLM 后端源码：<https://github.com/opendatalab/MinerU/blob/master/mineru/backend/vlm/vlm_analyze.py>
- MinerU hybrid 后端源码：<https://github.com/opendatalab/MinerU/blob/master/mineru/backend/hybrid/hybrid_analyze.py>
