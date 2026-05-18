"""
带 Cross-Encoder 重排序的混合检索器

在原有 BM25 + FAISS + RRF 的基础上，新增一轮 Cross-Encoder 精排。

检索流程：
  BM25 召回 ──┐
               ├─→ RRF 融合排序 ─→ 取 top_k 候选 ─→ Cross-Encoder 精排 ─→ 最终结果
  FAISS 召回 ─┘

为什么需要重排序：
  BM25 和向量检索都是"双塔模型"——query 和 document 分别编码再算相似度。
  这种方式快，但 query 和 document 无法交互，精度有限。
  Cross-Encoder 是"单塔模型"——把 query 和 document 拼接后一起编码，
  能捕获更细粒度的语义关系，精度更高，但速度慢（所以只对候选集精排，不做全库检索）。

学习要点：
1. 双塔 vs 单塔的 tradeoff：速度 vs 精度
2. 重排序的位置：在召回之后、返回之前
3. CrossEncoder 的 API：sentence_transformers.CrossEncoder
"""

import os
import jieba
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import json
from langchain_core.documents import Document

# ---- 新增：CrossEncoder ----
# 需要安装：pip install sentence-transformers
from sentence_transformers import CrossEncoder

os.environ["HF_HOME"] = "D:/genealogy_rag/hf_cache"


class HybridRetrieverWithRerank:
    """
    带重排序的混合检索器。

    相比原版 HybridRetriever，新增了 Cross-Encoder 精排步骤。
    整体流程：BM25 + FAISS → RRF 融合 → Cross-Encoder 重排序 → 返回结果
    """

    def __init__(
        self,
        documents: list[Document],
        persist_path: str = "./genealogy_index",
        embedding_model: str = "D:/genealogy_rag/hf_cache/models--shibing624--text2vec-base-chinese/snapshots/183bb99aa7af74355fb58d16edf8c13ae7c5433e",
        bm25_k: int = 5,
        vector_k: int = 20,
        hybrid_retriever_k: int = 20,
        hybrid_top_k: int = 10,
        rrf_k: int = 60,
        # ---- 新增：重排序参数 ----
        rerank_model: str = "BAAI/bge-reranker-base",  # Cross-Encoder 模型
        rerank_top_k: int = 5,                          # 精排后最终返回数量
    ):
        self.documents = documents
        self.persist_path = persist_path
        self.embedding_model = embedding_model
        self.bm25_k = bm25_k
        self.vector_k = vector_k
        self.hybrid_retriever_k = hybrid_retriever_k
        self.hybrid_top_k = hybrid_top_k
        self.rrf_k = rrf_k
        self.rerank_top_k = rerank_top_k

        self.vectorstore = None
        self.bm25 = None

        self._init_embeddings()
        self._init_vectorstore()
        self._init_bm25()
        # ---- 新增：初始化 Cross-Encoder ----
        self._init_reranker(rerank_model)

    # ----------------------------
    # 分词函数（和原版相同）
    # ----------------------------
    @staticmethod
    def tokenize(text):
        return list(jieba.cut(text))

    # ----------------------------
    # 初始化 embedding（和原版相同）
    # ----------------------------
    def _init_embeddings(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model
        )

    # ----------------------------
    # 向量库（和原版相同）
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
    # BM25（和原版相同）
    # ----------------------------
    def _init_bm25(self):
        print("[INFO] 构建 BM25 检索器...")
        self.bm25 = BM25Retriever.from_documents(
            self.documents,
            k=self.bm25_k,
            preprocess_func=self.tokenize
        )

    # ----------------------------
    # 新增：初始化 Cross-Encoder 重排序器
    # ----------------------------
    def _init_reranker(self, model_name: str):
        """
        初始化 Cross-Encoder 模型。

        CrossEncoder 的工作方式：
        - 输入：(query, document) 拼接的文本对
        - 输出：一个相关性分数（越高越相关）
        - 和双塔模型不同，CrossEncoder 在编码时就能看到 query 和 document 的交互信息

        常用模型：
        - BAAI/bge-reranker-base：中文，base 规模，平衡速度和效果
        - BAAI/bge-reranker-large：中文，large 规模，效果更好但更慢
        - BAAI/bge-reranker-v2-m3：多语言，支持中英文
        """
        print(f"[INFO] 加载 Cross-Encoder 重排序器: {model_name}")
        try:
            self.reranker = CrossEncoder(model_name, max_length=512)
            print("[INFO] Cross-Encoder 加载完成")
        except Exception as e:
            print(f"[WARNING] Cross-Encoder 加载失败: {e}")
            print("[WARNING] 将跳过重排序，退化为普通混合检索")
            self.reranker = None

    # ----------------------------
    # 获取 retriever（和原版相同）
    # ----------------------------
    def get_vector_retriever(self, k=None):
        if k is None:
            k = self.vector_k
        return self.vectorstore.as_retriever(search_kwargs={"k": k})

    def get_bm25_retriever(self, k=None):
        if k is None:
            k = self.bm25_k
        self.bm25.k = k
        return self.bm25

    # ----------------------------
    # 新增：重排序方法
    # ----------------------------
    def rerank(self, query: str, docs: list[Document], top_k: int = None) -> list[Document]:
        """
        用 Cross-Encoder 对候选文档重排序。

        Args:
            query: 用户查询
            docs: RRF 融合后的候选文档列表
            top_k: 精排后返回的文档数量

        Returns:
            重排序后的文档列表（按 Cross-Encoder 分数降序）

        工作原理：
        1. 把每个 doc 和 query 组成 pair：(query, doc.page_content)
        2. CrossEncoder 对每个 pair 打分
        3. 按分数降序排列，取 top_k
        """
        if top_k is None:
            top_k = self.rerank_top_k

        if self.reranker is None:
            # Cross-Encoder 加载失败时，退化为普通排序
            return docs[:top_k]

        if not docs:
            return []

        # 构建 (query, document) 文本对
        pairs = [(query, doc.page_content) for doc in docs]

        # Cross-Encoder 打分
        # 每个 pair 输出一个 float 分数，越高表示越相关
        scores = self.reranker.predict(pairs)

        # 按分数降序排列
        scored_docs = list(zip(scores, docs))
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        return [doc for _, doc in scored_docs[:top_k]]

    # ----------------------------
    # 混合检索 + 重排序
    # ----------------------------
    def hybrid_search(self, query, retriever_k=None, top_k=None, rrf_k=None, rerank_top_k=None):
        """
        混合检索 + Cross-Encoder 重排序。

        完整流程：
        1. BM25 召回 retriever_k 个候选
        2. FAISS 向量召回 retriever_k 个候选
        3. RRF 融合排序，取 top_k 个候选
        4. Cross-Encoder 对 top_k 个候选精排，取 rerank_top_k 个最终结果

        Args:
            query: 查询文本
            retriever_k: 每个检索器返回的文档数量
            top_k: RRF 融合后保留的候选数量（给 Cross-Encoder 用的输入）
            rrf_k: RRF 平滑参数
            rerank_top_k: 精排后最终返回数量
        """
        retriever_k = retriever_k if retriever_k is not None else self.hybrid_retriever_k
        top_k = top_k if top_k is not None else self.hybrid_top_k
        rrf_k = rrf_k if rrf_k is not None else self.rrf_k
        rerank_top_k = rerank_top_k if rerank_top_k is not None else self.rerank_top_k

        # ---- 第一步：双路召回 ----
        vec_docs = self.get_vector_retriever(retriever_k).invoke(query)
        bm25_docs = self.get_bm25_retriever(retriever_k).invoke(query)

        # ---- 第二步：RRF 融合排序 ----
        scores = {}
        doc_map = {}

        for rank, doc in enumerate(vec_docs, start=1):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0) + 1 / (rrf_k + rank)

        for rank, doc in enumerate(bm25_docs, start=1):
            key = doc.page_content
            doc_map[key] = doc
            scores[key] = scores.get(key, 0) + 1 / (rrf_k + rank)

        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        rrf_results = [doc_map[key] for key, _ in sorted_docs[:top_k]]

        # ---- 第三步：Cross-Encoder 精排 ----
        final_results = self.rerank(query, rrf_results, top_k=rerank_top_k)

        return final_results


if __name__ == "__main__":
    from langchain_core.documents import Document

    # 加载文档
    with open(r"D:\genealogy_rag\族谱数据识别后\genealogy_records_all.json", 'r', encoding='utf-8') as f:
        data = json.load(f)

    documents = [Document(page_content=item["text"], metadata=item.get("metadata", {}))
                 for item in data]

    print(f"加载了 {len(documents)} 个文档")

    # 创建带重排序的检索器
    retriever = HybridRetrieverWithRerank(
        documents=documents,
        hybrid_retriever_k=10,   # 每路召回 10 个
        hybrid_top_k=10,         # RRF 融合后保留 10 个候选
        rrf_k=20,
        rerank_top_k=5,          # 精排后最终返回 5 个
    )

    # 交互式测试
    while True:
        query = input("\n请输入搜索词 (输入q退出): ").strip()
        if query.lower() == 'q':
            break
        if not query:
            continue

        results = retriever.hybrid_search(query)
        print(f"\n找到 {len(results)} 个结果:")
        for i, doc in enumerate(results, 1):
            print(f"{i}. {doc.page_content[:150]}...")
