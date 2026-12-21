"""
01. 向量检索底层逻辑实战演示：
- 余弦相似度 (Cosine) vs 点积 (Dot Product) vs 欧氏距离 (L2)
- L2 归一化后的数学等价性验证 + 未归一化导致“长向量霸榜”的真实踩坑演示
- 暴力全扫 (Flat KNN) vs 倒排聚类索引 (IVF) 的召回率与计算量权衡实验

运行方式：
    python3 src/01_vector_similarity_and_ann.py
"""

from __future__ import annotations

import math
import random
from typing import List, Sequence, Tuple


def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def l2_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def l2_normalize(v: Sequence[float]) -> List[float]:
    norm = l2_norm(v)
    if norm == 0.0:
        return [0.0 for _ in v]
    return [x / norm for x in v]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    denom = l2_norm(a) * l2_norm(b)
    return 0.0 if denom == 0.0 else dot_product(a, b) / denom


def l2_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def demonstrate_normalization_pitfall() -> None:
    """演示：未归一化时 Dot Product 如何被大模长无关文档误导，以及归一化后的三者等价性。"""
    query = [0.90, 0.40, 0.10]
    docs = {
        "doc_relevant (差旅住宿核销标准)": [0.88, 0.42, 0.12],  # 方向几乎与 query 一致
        "doc_unrelated_huge_norm (超长无关文档)": [2.00, 3.00, 8.00],  # 方向偏离但模长极大
        "doc_partial (员工考勤管理办法)": [0.50, 0.50, 0.60],
    }

    print("=== 1. 未归一化时：Dot Product 出现“大模长霸榜”陷阱 ===")
    raw_cos = sorted(
        ((name, cosine_similarity(query, vec)) for name, vec in docs.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    raw_dot = sorted(
        ((name, dot_product(query, vec)) for name, vec in docs.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    print(f"  Cosine Top-1: {raw_cos[0][0]} (score={raw_cos[0][1]:.4f})")
    print(f"  Dot    Top-1: {raw_dot[0][0]} (score={raw_dot[0][1]:.4f})  <-- 误召回无关文档！")

    print("\n=== 2. 执行 L2 归一化后：Cosine = Dot = 1 - L2^2 / 2 ===")
    q_norm = l2_normalize(query)
    for name, vec in docs.items():
        v_norm = l2_normalize(vec)
        cos = cosine_similarity(q_norm, v_norm)
        dot = dot_product(q_norm, v_norm)
        l2_equiv = 1.0 - 0.5 * (l2_distance(q_norm, v_norm) ** 2)
        print(f"  {name:34s} | cos={cos:.6f} | dot={dot:.6f} | 1-L2²/2={l2_equiv:.6f}")


class SimpleIVFIndex:
    """教学用极简 IVF_FLAT 倒排聚类索引（K-Means 分桶 + nprobe 局部搜索）。"""

    def __init__(self, nlist: int = 16, seed: int = 42) -> None:
        self.nlist = nlist
        self.rng = random.Random(seed)
        self.centroids: List[List[float]] = []
        self.buckets: List[List[Tuple[int, List[float]]]] = []

    def build(self, vectors: List[List[float]], iters: int = 8) -> None:
        dim = len(vectors[0])
        self.centroids = [list(v) for v in self.rng.sample(vectors, self.nlist)]

        for _ in range(iters):
            clusters: List[List[List[float]]] = [[] for _ in range(self.nlist)]
            for v in vectors:
                cid = max(range(self.nlist), key=lambda i: dot_product(v, self.centroids[i]))
                clusters[cid].append(v)
            for i, cluster in enumerate(clusters):
                if cluster:
                    mean = [sum(vec[d] for vec in cluster) / len(cluster) for d in range(dim)]
                    self.centroids[i] = l2_normalize(mean)

        self.buckets = [[] for _ in range(self.nlist)]
        for idx, v in enumerate(vectors):
            cid = max(range(self.nlist), key=lambda i: dot_product(v, self.centroids[i]))
            self.buckets[cid].append((idx, v))

    def search(self, query: List[float], top_k: int = 5, nprobe: int = 3) -> Tuple[List[int], int]:
        centroid_scores = sorted(
            ((i, dot_product(query, c)) for i, c in enumerate(self.centroids)),
            key=lambda x: x[1],
            reverse=True,
        )
        candidates: List[Tuple[int, float]] = []
        scanned = len(self.centroids)
        for cid, _ in centroid_scores[:nprobe]:
            for doc_idx, vec in self.buckets[cid]:
                scanned += 1
                candidates.append((doc_idx, dot_product(query, vec)))
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [idx for idx, _ in candidates[:top_k]], scanned


def benchmark_flat_vs_ivf() -> None:
    """演示：IVF 通过调节 nprobe 在计算量与 Recall@5 之间的经典权衡。"""
    rng = random.Random(7)
    num_docs, dim = 2000, 32
    # 生成带聚簇结构的数据以贴近真实文本语义分布
    anchors = [l2_normalize([rng.gauss(0, 1) for _ in range(dim)]) for _ in range(20)]
    corpus = []
    for _ in range(num_docs):
        base = rng.choice(anchors)
        noisy = [x + rng.gauss(0, 0.25) for x in base]
        corpus.append(l2_normalize(noisy))

    queries = [
        l2_normalize([x + rng.gauss(0, 0.25) for x in rng.choice(anchors)])
        for _ in range(30)
    ]

    ivf = SimpleIVFIndex(nlist=20, seed=7)
    ivf.build(corpus)

    print("\n=== 3. Flat 暴力扫描 vs IVF (nlist=20) 召回与扫描量权衡 ===")
    for nprobe in (1, 2, 4, 8):
        recalls = []
        total_scanned = 0
        for q in queries:
            exact = sorted(
                range(num_docs), key=lambda i: dot_product(q, corpus[i]), reverse=True
            )[:5]
            approx, scanned = ivf.search(q, top_k=5, nprobe=nprobe)
            total_scanned += scanned
            recalls.append(len(set(exact) & set(approx)) / 5.0)
        avg_recall = sum(recalls) / len(recalls)
        avg_scan_ratio = (total_scanned / len(queries)) / num_docs * 100
        print(
            f"  nprobe={nprobe:2d} | 仅扫描 {avg_scan_ratio:5.1f}% 向量 | Recall@5 = {avg_recall * 100:5.1f}%"
        )


if __name__ == "__main__":
    demonstrate_normalization_pitfall()
    benchmark_flat_vs_ivf()
