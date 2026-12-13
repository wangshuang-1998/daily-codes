RAG（Retrieval-Augmented Generation，检索增强生成）
核心：先从外部知识库检索相关片段，再把【问题+检索上下文】交给大模型生成回答，属于开卷方案，区别于微调。

一、适用价值
1. 减轻大模型幻觉，支持答案溯源
2. 知识更新便捷，不用重新训练模型
3. 支持私有、行业、实时资料
4. 减少长上下文token消耗

二、两大阶段
1. 离线建库（预处理）
文档加载清洗 → 文本切分Chunk → Embedding向量化 → 向量库建索引入库（向量+原文+元数据）
2. 在线推理（用户提问）
Query优化改写 → 检索召回 → 后处理（过滤、Rerank重排） → 拼接Prompt → LLM生成答案

三、检索类型
- 稠密检索（向量）：语义匹配，同义不同词场景
- 稀疏检索（BM25关键词）：专有名词、编号精准匹配
- 混合检索Hybrid：工程常用，兼顾语义+关键词
- 进阶：GraphRAG（知识图谱）、Agentic RAG（自主判断是否检索）

四、三代RAG
1. Naive RAG：基础版，分块+向量召回+拼提示词，召回噪声大
2. Advanced RAG：增加查询改写、重排、上下文压缩、自适应分块、路由
3. Modular/Agent RAG：模块化，动态选择检索器、工具，多轮自主检索

五、核心组件
文档加载器、文本分割器、Embedding模型、向量数据库、检索器、重排模型、LLM、提示词模块；元数据用于过滤、溯源、权限控制

六、常见问题与优化
问题：分块不合理、召回不准、上下文噪声、模型丢关键信息、仍存在幻觉、成本高
优化：语义分块、查询改写、混合检索、重排、上下文压缩、多索引路由、评估闭环

七、评估指标
检索：Recall召回率、Precision精确率、MRR、NDCG
生成：事实忠实度、相关性、事实正确率、引用准确率

八、RAG vs 微调
RAG：知识外置，更新快、可溯源，适合经常变动的事实资料
微调：知识/风格打进权重，适合固定输出格式、风格对齐，更新成本高

九、局限
知识库本身有错则输出出错；不能彻底消除幻觉，需要数据治理、权限、人工审核
应用：企业知识库、文档问答、行业智能客服、专业资料助手


import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# 加载向量化模型
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# 文档库
docs = [
    "RAG 全称检索增强生成，分为离线建库和在线推理两个阶段",
    "BM25 是稀疏关键词检索，适合专有名词匹配",
    "向量检索是稠密检索，擅长语义相似匹配",
    "混合检索同时使用 BM25 和向量检索，提升召回效果",
    "RAG 可以缓解大模型幻觉，支持私有知识库问答"
]

# 1. BM25 准备
tokenized_docs = [doc.split(" ") for doc in docs]
bm25 = BM25Okapi(tokenized_docs)

# 2. 向量库准备
doc_embeds = embed_model.encode(docs, normalize_embeddings=True)

def hybrid_search(query: str, top_k: int = 3, alpha: float = 0.5):
    """
    混合检索：alpha 控制权重
    alpha=0 只 BM25；alpha=1 只向量
    """
    # BM25 分数
    tokenized_query = query.split(" ")
    bm25_scores = np.array(bm25.get_scores(tokenized_query))
    # 归一化 BM25
    if bm25_scores.max() > 0:
        bm25_scores = bm25_scores / bm25_scores.max()

    # 向量相似度
    q_embed = embed_model.encode(query, normalize_embeddings=True)
    vec_scores = np.array(doc_embeds @ q_embed.T)

    # 融合分数
    final_scores = alpha * vec_scores + (1 - alpha) * bm25_scores

    # 排序取 top
    idx_sorted = np.argsort(final_scores)[::-1]
    result = []
    for idx in idx_sorted[:top_k]:
        result.append({
            "doc": docs[idx],
            "score": float(final_scores[idx])
        })
    return result


if __name__ == "__main__":
    q = "混合检索的原理是什么"
    res = hybrid_search(q, top_k=3, alpha=0.5)
    for item in res:
        print(item)
