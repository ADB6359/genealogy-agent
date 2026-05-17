import os
import jieba
# from langchain_community.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import json
from langchain_core.documents import Document

# 设置 HuggingFace 缓存目录，避免网络连接
os.environ["HF_HOME"] = "D:/genealogy_rag/hf_cache"


class HybridRetriever:
    def __init__(
        self,
        documents: list[Document],
        persist_path: str = "./genealogy_index",
        embedding_model: str = "D:/genealogy_rag/hf_cache/models--shibing624--text2vec-base-chinese/snapshots/183bb99aa7af74355fb58d16edf8c13ae7c5433e",
        bm25_k: int = 5,
        vector_k: int = 20,      # 新增：向量检索默认返回数量
        hybrid_retriever_k: int = 20,  # 新增：混合检索时每个检索器返回数量
        hybrid_top_k: int = 10,        # 新增：混合检索最终返回数量
        rrf_k: int = 60,               # 新增：RRF平滑参数
    ):
        self.documents = documents
        self.persist_path = persist_path
        self.embedding_model = embedding_model
        self.bm25_k = bm25_k
        self.vector_k = vector_k
        self.hybrid_retriever_k = hybrid_retriever_k
        self.hybrid_top_k = hybrid_top_k
        self.rrf_k = rrf_k

        self.vectorstore = None
        self.bm25 = None

        self._init_embeddings()
        self._init_vectorstore()
        self._init_bm25()

    # ----------------------------
    # 分词函数
    # ----------------------------
    @staticmethod
    def tokenize(text):
        return list(jieba.cut(text))

    # ----------------------------
    # 初始化 embedding
    # ----------------------------
    def _init_embeddings(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model
        )

    # ----------------------------
    # 向量库：存在则加载，否则创建
    # ----------------------------
    def _init_vectorstore(self):
        if os.path.exists(self.persist_path):
            print("[INFO] 加载已有 FAISS 向量库...")
            self.vectorstore = FAISS.load_local(
                self.persist_path,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
        else:
            print("[INFO] 创建新的 FAISS 向量库...")
            self.vectorstore = FAISS.from_documents(
                self.documents,
                self.embeddings
            )
            self.vectorstore.save_local(self.persist_path)

    # ----------------------------
    # BM25：每次重新构建（推荐）
    # ----------------------------
    def _init_bm25(self):
        print("[INFO] 构建 BM25 检索器...")
        self.bm25 = BM25Retriever.from_documents(
            self.documents,
            k=self.bm25_k,
            preprocess_func=self.tokenize
        )

    # ----------------------------
    # 获取 retriever
    # ----------------------------

    def get_vector_retriever(self, k=None):
        """获取向量检索器，k为None时使用默认值"""
        if k is None:
            k = self.vector_k
        return self.vectorstore.as_retriever(search_kwargs={"k": k})

    def get_bm25_retriever(self, k=None):
        """获取BM25检索器，k为None时使用默认值"""
        if k is None:
            k = self.bm25_k
        self.bm25.k = k
        return self.bm25

    def hybrid_search(self, query, retriever_k=None, top_k=None, rrf_k=None):
        """
        混合检索，参数为None时使用__init__中的默认值
        
        Args:
            query: 查询文本
            retriever_k: 每个检索器返回的文档数量
            top_k: 最终返回的文档数量
            rrf_k: RRF平滑参数
        """
        # 使用实例默认值或传入的参数
        retriever_k = retriever_k if retriever_k is not None else self.hybrid_retriever_k
        top_k = top_k if top_k is not None else self.hybrid_top_k
        rrf_k = rrf_k if rrf_k is not None else self.rrf_k
        
        vec_docs = self.get_vector_retriever(retriever_k).invoke(query)
        bm25_docs = self.get_bm25_retriever(retriever_k).invoke(query)

        scores = {}
        doc_map = {}

        # 向量检索打分
        for rank, doc in enumerate(vec_docs, start=1):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0) + 1 / (rrf_k + rank)

        # BM25打分
        for rank, doc in enumerate(bm25_docs, start=1):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0) + 1 / (rrf_k + rank)

        # 排序并返回
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[key] for key, _ in sorted_docs[:top_k]]
    

if __name__ == "__main__":
    import json
    from langchain_core.documents import Document
    
    # 加载文档
    with open(r"D:\genealogy_rag\族谱数据识别后\genealogy_records_all.json", 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    documents = [Document(page_content=item["text"], metadata=item.get("metadata", {})) 
                 for item in data]
    
    print(f"加载了 {len(documents)} 个文档")
    
    # 创建检索器（所有配置在这里）
    retriever = HybridRetriever(
        documents=documents,
        hybrid_retriever_k=5,  # 每个检索器返回30个
        hybrid_top_k=5,        # 最终返回10个
        rrf_k=10
    )
    
    # 交互式测试
    while True:
        query = input("\n请输入搜索词 (输入q退出): ").strip()
        if query.lower() == 'q':
            break
        if not query:
            continue
        
        # 使用默认配置搜索
        results = retriever.hybrid_search(query)
        print(f"\n找到 {len(results)} 个结果:")
        for i, doc in enumerate(results, 1):
            print(f"{i}. {doc.page_content[:150]}...")