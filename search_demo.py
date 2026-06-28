"""
semantic-search-demo — 中文文档向量搜索
第6周项目：Embedding 与向量搜索

核心流程：
1. 加载中文 Embedding 模型（BGE-small-zh）
2. 把所有文档转成向量
3. 用户输入查询 → 转成向量 → 找最相似的文档
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# ========== 第1步：加载模型 ==========
print("📦 加载 Embedding 模型...")
# BGE-small-zh: 智源开源，中文效果好，模型小适合 CPU 跑
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
print(f"   模型维度: {model.get_sentence_embedding_dimension()}")

# ========== 第2步：准备文档 ==========
print("\n📄 加载文档...")
with open("data/documents.txt", "r", encoding="utf-8") as f:
    documents = [line.strip() for line in f if line.strip()]

print(f"   文档数量: {len(documents)}")
for i, doc in enumerate(documents):
    print(f"   [{i}] {doc[:50]}...")

# ========== 第3步：生成文档向量 ==========
print("\n🔄 生成文档向量...")
doc_embeddings = model.encode(documents, normalize_embeddings=True)
print(f"   向量矩阵形状: {doc_embeddings.shape}")

# ========== 第4步：搜索函数 ==========
def search(query: str, top_k: int = 3):
    """输入查询，返回最相关的 top_k 个文档"""
    # 将查询转为向量
    query_embedding = model.encode([query], normalize_embeddings=True)[0]
    
    # 计算余弦相似度（向量已归一化，点积=余弦相似度）
    similarities = np.dot(doc_embeddings, query_embedding)
    
    # 取 top_k
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    print(f"\n🔍 查询: {query}")
    print("=" * 60)
    for rank, idx in enumerate(top_indices, 1):
        print(f"  #{rank} (相似度: {similarities[idx]:.4f})")
        print(f"     {documents[idx]}")
        print()
    return [(idx, similarities[idx]) for idx in top_indices]

# ========== 第5步：测试搜索 ==========
print("\n" + "=" * 60)
print("🧪 测试搜索")
print("=" * 60)

# 测试 1：明确的技术查询
search("什么是 Transformer 架构？")

# 测试 2：语义相近的查询（注意：文档里没有"神经网络"这个词出现在所有相关文档里）
search("深度神经网络怎么训练？")

# 测试 3：跨领域查询
search("数学的基础分支有哪些？")

print("\n✅ 搜索演示完成！")
print("\n💡 观察要点：")
print("   1. 搜索不是关键词匹配，是语义匹配")
print("   2. '深度神经网络' 能找到 '深度学习' —— 这就是 Embedding 的威力")
print("   3. '数学分支' 能找到 '微积分' —— 即使文档里没有'分支'这个词")
