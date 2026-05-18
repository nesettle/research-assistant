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
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# 主对话模型（用于问答和方案生成）
# 双卡3090推荐: qwen2.5:32b
# 单卡3090推荐: qwen2.5:14b
# 显存不够时:   qwen2.5:7b
LLM_MODEL = "qwen3:4b"

# Embedding 模型（用于将文本转为向量）
EMBEDDING_MODEL = "qwen3-embedding:0.6b"

# LLM 参数
LLM_TEMPERATURE = 0.3       # 生成随机性 (0=确定性, 1=更随机)
LLM_NUM_CTX = 32768          # 上下文窗口大小（qwen3:4b 最大支持 32768）
LLM_NUM_PREDICT = 8192       # 单次最大输出长度（含思考+正文，需小于 num_ctx 减去输入 token 数）
LLM_KEEP_ALIVE = "30m"       # 模型保持加载时长
LLM_ALLOW_THINKING = True    # 开启深度思考，模型会先推理再回答
LLM_TOP_P = 0.9              # 核采样参数
LLM_REQUEST_TIMEOUT = 600    # Ollama 单次请求超时（秒），页面问答最多等待约10分钟
LLM_STABLE_NUM_PREDICT = 8192 # 稳定问答模式的输出上限

# ============================================================
# 文本分块配置
# ============================================================
CHUNK_SIZE = 800              # 每个文本块的最大字符数
CHUNK_OVERLAP = 200           # 相邻文本块的重叠字符数

# ============================================================
# 旧 ChromaDB 配置（仅用于识别历史数据目录，不再作为运行后端）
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
RETRIEVAL_TOP_K = 8           # 检索返回的最相关文本块数量
RETRIEVAL_SCORE_THRESHOLD = 0.0  # 相似度阈值（低于此值的结果不返回）
MAX_RAG_CONTEXT_CHARS = 8000  # 传入模型的参考资料字符上限，防止 top_k 过大挤爆上下文

# ============================================================
# RAG-Anything / LightRAG 配置（当前唯一 RAG 后端）
# ============================================================
LIGHTRAG_WORKING_DIR = os.path.join(BASE_DIR, "data", "lightrag_db")
LIGHTRAG_OUTPUT_DIR = os.path.join(BASE_DIR, "data", "raganything_output")
LIGHTRAG_LLM_MODEL = LLM_MODEL
LIGHTRAG_EMBEDDING_MODEL = EMBEDDING_MODEL
LIGHTRAG_VISION_MODEL = "qwen2.5vl:7b"
LIGHTRAG_API_BASE = os.getenv("LIGHTRAG_API_BASE", f"{OLLAMA_BASE_URL.rstrip('/')}/v1")
LIGHTRAG_API_KEY = "ollama"
LIGHTRAG_EMBEDDING_DIM = 1024
LIGHTRAG_EMBEDDING_MAX_TOKEN_SIZE = 8192
RAGANYTHING_PARSER = "mineru"
RAGANYTHING_PARSE_METHOD = "auto"
RAGANYTHING_MINERU_BACKEND = "hybrid-auto-engine"  # MinerU 原生高精度多模态解析
RAGANYTHING_MINERU_LANG = "en"
RAGANYTHING_MINERU_FORMULA = True
RAGANYTHING_MINERU_TABLE = True
RAGANYTHING_DEFAULT_MODE = "hybrid"
RAGANYTHING_ENABLE_IMAGE_PROCESSING = True
RAGANYTHING_ENABLE_TABLE_PROCESSING = True
RAGANYTHING_ENABLE_EQUATION_PROCESSING = True

# ============================================================
# 网络搜索配置
# ============================================================
WEB_SEARCH_MAX_RESULTS = 8   # 每次搜索返回的最大结果数

# ============================================================
# Streamlit 界面配置
# ============================================================
PAGE_TITLE = "🔬 科研辅助系统"
PAGE_ICON = "🔬"
MAX_CHAT_HISTORY = 8          # 聊天历史最大保留轮数
MAX_CHAT_HISTORY_CHARS = 3000 # 传入模型的聊天历史字符上限
