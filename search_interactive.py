"""
semantic-search-demo v2 — 交互式中文文档向量搜索
第6周项目 Day 2：交互式搜索 + 自定义文档

用法：
  python3 search_interactive.py          # 搜索已有文档
  python3 search_interactive.py --add    # 添加新文档
"""

import numpy as np
import pickle
import os
import sys
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
DOC_FILE = os.path.join(DATA_DIR, "documents.txt")
INDEX_FILE = os.path.join(DATA_DIR, "embeddings.pkl")

# ========== 加载文档 ==========
def load_documents():
    if not os.path.exists(DOC_FILE):
        return []
    with open(DOC_FILE, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def save_documents(docs):
    with open(DOC_FILE, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(d + "\n")

# ========== 构建/加载向量索引 ==========
def build_index(model, docs):
    print("🔄 生成向量索引...")
    embeddings = model.encode(docs, normalize_embeddings=True)
    with open(INDEX_FILE, "wb") as f:
        pickle.dump(embeddings, f)
    print(f"   ✅ 索引已保存 ({embeddings.shape[0]} 条，{embeddings.shape[1]} 维)")
    return embeddings

def load_index():
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "rb") as f:
            return pickle.load(f)
    return None

# ========== 搜索 ==========
def search(model, docs, doc_embeddings, query, top_k=3):
    query_vec = model.encode([query], normalize_embeddings=True)[0]
    similarities = np.dot(doc_embeddings, query_vec)
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    print(f"\n🔍 查询: 「{query}」")
    print("=" * 55)
    for rank, idx in enumerate(top_indices, 1):
        sim = similarities[idx]
        bar = "█" * int(sim * 30)
        print(f"  #{rank}  [{sim:.4f}] {bar}")
        print(f"     {docs[idx]}")
        print()
    return top_indices

# ========== 交互模式 ==========
def interactive_mode():
    print("📦 加载 BGE-small-zh 模型...")
    model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    
    docs = load_documents()
    if not docs:
        print("❌ 没有文档，请先运行 --add 添加文档")
        return
    
    doc_embeddings = load_index()
    if doc_embeddings is None or len(doc_embeddings) != len(docs):
        doc_embeddings = build_index(model, docs)
    
    print(f"\n✅ 已加载 {len(docs)} 篇文档，可以开始搜索了！")
    print("   （输入 /add 添加文档，输入 /list 查看所有文档，输入 /quit 退出）\n")
    
    while True:
        try:
            query = input("🔎 请输入查询 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见！")
            break
        
        if not query:
            continue
        if query == "/quit":
            print("👋 再见！")
            break
        if query == "/list":
            print(f"\n📚 当前共 {len(docs)} 篇文档：")
            for i, d in enumerate(docs):
                print(f"  [{i}] {d[:80]}...")
            print()
            continue
        if query == "/add":
            print("📝 请输入要添加的文档（输入空行结束）：")
            new_docs = []
            while True:
                line = input("   > ").strip()
                if not line:
                    break
                new_docs.append(line)
            if new_docs:
                docs.extend(new_docs)
                save_documents(docs)
                doc_embeddings = build_index(model, docs)
                print(f"   ✅ 已添加 {len(new_docs)} 篇，重建索引完成\n")
            continue
        
        search(model, docs, doc_embeddings, query)

# ========== 批量添加模式 ==========
def add_mode():
    print("📦 加载 BGE-small-zh 模型...")
    model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    
    docs = load_documents()
    print(f"📝 当前已有 {len(docs)} 篇文档")
    print("   请输入要添加的文档内容（输入空行结束）：\n")
    
    new_docs = []
    while True:
        line = input("> ").strip()
        if not line:
            break
        new_docs.append(line)
    
    if new_docs:
        docs.extend(new_docs)
        save_documents(docs)
        build_index(model, docs)
        print(f"\n✅ 已添加 {len(new_docs)} 篇，总共 {len(docs)} 篇")
    else:
        print("❌ 没有添加任何文档")

# ========== 主入口 ==========
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--add":
        add_mode()
    else:
        interactive_mode()
