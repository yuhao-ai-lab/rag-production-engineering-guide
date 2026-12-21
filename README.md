# RAG 生产级工程实战指南 · 配套开源代码库

> 出品：**钰淏AI笔记**  
> 本仓库为《**RAG 生产级工程实战指南（23 页图文精排电子手册）**》的官方配套开源代码库。  
> 所有模块均采用 **Python 3.10+ 标准库实现（零外部依赖、无需付费 API Key）**，覆盖生产级 RAG 最核心的 5 大工程机制与全量单元测试，克隆后可直接运行验证。

![生产级 RAG 全链路基线架构](./docs/assets/01-rag-production-baseline.svg)

---

## 仓库目录结构

```text
rag-production-engineering-guide/
├── docs/
│   ├── OUTLINE.md                            # 23 页精排手册章节目录与核心知识点大纲
│   └── assets/
│       └── 01-rag-production-baseline.svg    # 预览架构图：生产级 RAG 全链路基线架构
├── src/                                      # 零外部依赖、Python 3.10+ 直接可运行实战模块
│   ├── 01_vector_similarity_and_ann.py       # 余弦/点积/L2 几何等价性 + 未归一化踩坑 + SimpleIVF 实验
│   ├── 02_small_to_big_chunker.py            # Markdown 标题树 + 表格原子保护 + 上下文头 + 父子切块
│   ├── 03_hybrid_bm25_rrf_rerank.py          # 企业专有词典 BM25 + ACL 预过滤 + RRF 融合 + 阈值拒答
│   ├── 04_incremental_delta_sync.py          # SQLite Manifest + L1/L2/L3 三级指纹增量同步防幽灵引擎
│   └── 05_rag_eval_metrics.py                # Golden Dataset 离线评测（Recall@K / MRR / NDCG@K / 拒答率）
└── tests/
    └── test_all.py                           # 全模块单元测试（5/5）
```

---

## 快速开始（零外部依赖，开箱即跑）

```bash
git clone https://github.com/yuhao-ai-lab/rag-production-engineering-guide.git
cd rag-production-engineering-guide

# 1. 运行全量单元测试
python3 -m unittest discover -s tests -v

# 2. 逐个运行 5 个生产级 RAG 核心实战模块
python3 src/01_vector_similarity_and_ann.py
python3 src/02_small_to_big_chunker.py
python3 src/03_hybrid_bm25_rrf_rerank.py
python3 src/04_incremental_delta_sync.py
python3 src/05_rag_eval_metrics.py
```

---

## 模块与核心知识点对照

| 模块文件 | 解决的生产痛点 | 核心实现亮点 |
| --- | --- | --- |
| [`src/01_vector_similarity_and_ann.py`](./src/01_vector_similarity_and_ann.py) | 相似度选型混乱、未归一化导致长文档霸榜、ANN 召回与延迟权衡 | 数值验证归一化下 `Cosine = Dot = 1 - L2²/2`；手写 `SimpleIVFIndex` 对比 `nprobe` 召回/耗时曲线 |
| [`src/02_small_to_big_chunker.py`](./src/02_small_to_big_chunker.py) | 固定字数切块切碎 Markdown 表格、孤立段落丢失上下文 | 标题树解析、表格原子块保护、Contextual Chunk Headers 注入、Parent-Child 父子索引映射 |
| [`src/03_hybrid_bm25_rrf_rerank.py`](./src/03_hybrid_bm25_rrf_rerank.py) | 纯向量搜不到内部工号/制度编号、后过滤导致越权或空召回、低相关强答幻觉 | 自定义企业词典 BM25、ACL Pre-filtering、加权 RRF 融合与 Cross-Encoder 拒答阈值 |
| [`src/04_incremental_delta_sync.py`](./src/04_incremental_delta_sync.py) | 文档微调被迫全量重建向量库、旧分片残留引发“幽灵幻觉” | SQLite Manifest + L1 文档哈希 / L2 ACL 热更新 / L3 Chunk 集合差集（增量计算 + 精准清理） |
| [`src/05_rag_eval_metrics.py`](./src/05_rag_eval_metrics.py) | 改完参数全靠体感抽查，无法量化定位是检索问题还是生成问题 | Golden Dataset 离线评测：`Recall@K`、`MRR`、`NDCG@K`、负样本 `RejectionAcc` |

---

## 完整版《RAG 生产级工程实战指南》电子手册

本仓库免费开源全部 5 套核心工程代码与单元测试；完整的 **23 页 A4 杂志级精排 PDF 教程（含 6 张 2K 高清架构图 PNG + 完整数学推导 + 5 代架构对比决策矩阵 + 4 大真实行业案例深度拆解 + 7 天上线 Checklist）** 由 **「钰淏AI笔记」** 独立出品。

👉 查看完整章节大纲：[docs/OUTLINE.md](./docs/OUTLINE.md)
