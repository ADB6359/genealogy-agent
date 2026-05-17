"""
族谱 RAG 系统 - 核心配置（示例）
复制为 config.py 并填入真实值
"""
import os
os.environ["HF_HOME"] = r"<your_project_path>/hf_cache"

# 路径配置
PROJECT_DIR = r"<your_project_path>"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
INDEX_DIR = os.path.join(PROJECT_DIR, "index")
CACHE_DIR = os.path.join(PROJECT_DIR, "cache")

# 模型配置
EMBEDDING_MODEL = "shibing624/text2vec-base-chinese"

# 检索配置
RETRIEVER_K = 3
TOP_K = 3

# LLM 配置（需修改为你的 key）
LLM_API_KEY = "your-api-key-here"
BASE_URL = "https://api.deepseek.com/v1"
MODEL_NAME = "deepseek-chat"

# RRF 融合参数
RRF_K = 7

# 向量维度
EMBEDDING_DIM = 768

# 确保目录存在
for d in [DATA_DIR, INDEX_DIR, CACHE_DIR]:
    os.makedirs(d, exist_ok=True)
