# semantic-search-demo

中文文档向量搜索 Demo — 第6周项目：Embedding 与向量搜索

## 🎯 功能

- 将中文文档转为语义向量（Embedding）
- 输入自然语言查询，找到最相关的文档
- 交互式搜索（添加/删除文档、实时检索）

## 🛠 技术栈

- **Embedding 模型**: BGE-small-zh-v1.5（智源开源，512 维）
- **向量搜索**: NumPy 余弦相似度
- **框架**: sentence-transformers

## 📂 文件结构

```
├── data/
│   ├── documents.txt      # 文档库（可自定义）
│   └── embeddings.pkl     # 向量索引缓存
├── search_demo.py          # 基础搜索演示
├── search_interactive.py   # 交互式搜索（支持添加文档）
└── search_web.html         # 浏览器版（加载 HuggingFace CDN）
```

## 🚀 快速开始

```bash
# 安装依赖
pip install sentence-transformers numpy

# 方式一：运行基础演示
python3 search_demo.py

# 方式二：交互式搜索
python3 search_interactive.py
#   输入 /add  添加文档
#   输入 /list 查看所有文档
#   输入 /quit 退出

# 方式三：添加文档模式
python3 search_interactive.py --add
```

## 🔍 示例

```
查询: 什么是 Transformer 架构？
#1 [0.7309] Transformer 是一种基于自注意力机制的神经网络架构...
#2 [0.5871] BERT 是由 Google 提出的预训练语言表示模型...
#3 [0.5677] LoRA 是一种低秩适应方法...

查询: 数学有哪些分支？
#1 [0.6192] 微积分是数学的一个分支...
```

## 📝 自定义文档

编辑 `data/documents.txt`，每行一篇文档，或在交互模式中用 `/add` 添加。

## 📚 学习路径

本项目是 60 天 AI 基础搭建计划的第 6 周内容：
- 第 5 周：[qwen-lora-tutor](https://github.com/lalaland472/qwen-lora-tutor) — 微调入门
- 第 6 周：semantic-search-demo — Embedding 与向量搜索 ← 当前
- 第 7 周：dpo-mini-experiment — Alignment 入门
- 第 8 周：rag-knowledge-bot — RAG 系统
