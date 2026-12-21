# 《RAG 生产级工程实战指南》23 页完整手册章节大纲

> 出品：**钰淏AI笔记**  
> 本文件为 23 页精排 PDF 手册的完整章节索引，所有对应章节的可运行 Python 实战源码均已开源在本仓库 [`src/`](../src/) 目录中。

---

## 全文 8 大核心章节

1. **第 1 章 · 为什么 Naive RAG 在生产环境中必然翻车？**
   - 真实企业知识库的 5 类高频故障（表格断层、专有名词漏召、多租户越权、文档过期幻觉、缺乏拒答边界）
   - 生产级 RAG 基线全景架构（离线摄入 + 在线检索重排漏斗 + 离线评测闭环）
2. **第 2 章 · 向量检索的底层数学与 ANN 索引工程**
   - Embedding 语义空间几何直觉：为什么语义相近的文本向量距离也近
   - Cosine / 点积（Dot Product）/ 欧氏距离（L2）的严格数学等价推导与未归一化“长文本霸榜”陷阱
   - 百万/亿级向量的近似最近邻（ANN）索引：Flat / HNSW / IVF-PQ / DiskANN 核心原理、内存估算与调参速查表
   - 配套代码：[`src/01_vector_similarity_and_ann.py`](../src/01_vector_similarity_and_ann.py)
3. **第 3 章 · 切块工程（Chunking）与 Small-to-Big 父子索引**
   - 固定字数切块的三大反模式（切断表格、丢失上级标题、语义碎裂）
   - 结构感知切分（Markdown/PDF 标题树 + 表格原子块保护）
   - Contextual Chunk Headers 上下文路径注入与 Small-to-Big（小块精准召回 → 大父块喂给 LLM）工程实现
   - 配套代码：[`src/02_small_to_big_chunker.py`](../src/02_small_to_big_chunker.py)
4. **第 4 章 · 混合检索、Metadata 预过滤与 Cross-Encoder 重排漏斗**
   - 为什么纯向量检索搞不定内部工号、报错码与精确制度条款
   - 中文企业专有词典 BM25 + 向量双路召回 + RRF（倒数排名融合）数学机制与权重校准
   - ACL 权限过滤铁律：为什么必须是 Pre-filtering 而不是 Post-filtering
   - Bi-Encoder vs Cross-Encoder 本质差异与生产级拒答阈值（Threshold Rejection）设计
   - 配套代码：[`src/03_hybrid_bm25_rrf_rerank.py`](../src/03_hybrid_bm25_rrf_rerank.py)
5. **第 5 章 · 企业级文档增量更新（Delta Sync）引擎设计**
   - 为什么企业生产环境绝不能“文档一改就全量重建向量库”
   - 6 层增量同步引擎架构：CDC 监听 → L1 文档指纹短路 → L2 ACL 权限零重算热更新 → L3 Chunk 集合差集（仅 Embedding 变更块）→ 原子切换与旧分片精准清理（彻底消除幽灵分片）→ HNSW 定期压缩治理
   - 配套代码：[`src/04_incremental_delta_sync.py`](../src/04_incremental_delta_sync.py)
6. **第 6 章 · 5 代 RAG 架构演进与企业选型决策矩阵**
   - Naive RAG → Modular Hybrid RAG → Agentic RAG → GraphRAG / LightRAG → SAG / SAG2 / 时序图谱
   - 延迟、Token 成本、维护复杂度 vs 跨文档推理能力四象限对比与选型路由原则
7. **第 7 章 · 4 大主流企业场景实战案例与踩坑复盘**
   - 案例 A：金融/政企合规制度与多版本文档问答（强时效 + 强溯源 + 零容忍幻觉）
   - 案例 B：B2B SaaS 客服工单与故障知识库（专有错误码 + 频繁增量更新）
   - 案例 C：大型研发代码库与内部技术 Wiki 助手（AST 结构切块 + 权限隔离）
   - 案例 D：医疗/法务/投研跨文档多跳分析（混合检索 + 轻量图谱协同）
8. **第 8 章 · 离线评测体系（Eval）与 7 天生产上线 Checklist**
   - 为什么不能靠“体感抽查”调 RAG：拆解检索评测 vs 生成评测
   - Golden Dataset 构造规范与核心指标：`Recall@K`、`MRR`、`NDCG@K`、负样本拒答准确率
   - 生产上线前 7 天工程自检清单与监控告警指标
   - 配套代码：[`src/05_rag_eval_metrics.py`](../src/05_rag_eval_metrics.py)
