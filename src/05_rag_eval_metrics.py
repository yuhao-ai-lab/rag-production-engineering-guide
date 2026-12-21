"""
05. 生产级 RAG 检索层离线评测工具箱：
计算 Recall@K、MRR (Mean Reciprocal Rank)、NDCG@K 与 拒答准确率 (Rejection Accuracy)，
用数据量化“纯向量 vs 纯 BM25 vs Hybrid RRF”的真实收益，告别玄学调参。

运行方式：
    python3 src/05_rag_eval_metrics.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set


@dataclass
class EvalCase:
    query: str
    relevant_doc_ids: Set[str]  # 空集合表示“知识库中无答案，应触发拒答”


def recall_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 1.0 if not retrieved else 0.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def mrr_score(retrieved: Sequence[str], relevant: Set[str]) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 1.0 if not retrieved else 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retriever(
    cases: Sequence[EvalCase],
    predictions: Dict[str, List[str]],
    k: int = 3,
) -> Dict[str, float]:
    pos_recalls, pos_mrrs, pos_ndcgs = [], [], []
    neg_correct, neg_total = 0, 0

    for case in cases:
        preds = predictions.get(case.query, [])
        if not case.relevant_doc_ids:
            neg_total += 1
            if len(preds) == 0:
                neg_correct += 1
        else:
            pos_recalls.append(recall_at_k(preds, case.relevant_doc_ids, k))
            pos_mrrs.append(mrr_score(preds, case.relevant_doc_ids))
            pos_ndcgs.append(ndcg_at_k(preds, case.relevant_doc_ids, k))

    return {
        f"Recall@{k}": round(sum(pos_recalls) / max(1, len(pos_recalls)), 4),
        "MRR": round(sum(pos_mrrs) / max(1, len(pos_mrrs)), 4),
        f"NDCG@{k}": round(sum(pos_ndcgs) / max(1, len(pos_ndcgs)), 4),
        "RejectionAcc": round(neg_correct / max(1, neg_total), 4) if neg_total else 1.0,
    }


if __name__ == "__main__":
    golden_set = [
        EvalCase("报 ERR-4019 Raft 超时怎么修？", {"ops_raft_4019"}),
        EvalCase("出差住酒店最多能报多少钱？", {"hr_travel_policy"}),
        EvalCase("KUKA-KR210 报警码 E-0832 排查", {"ind_kuka_0832"}),
        EvalCase("公司明年股价会涨到多少？", set()),  # 负样本：应拒答
    ]

    # 模拟三套系统的真实检索表现
    pure_dense_preds = {
        "报 ERR-4019 Raft 超时怎么修？": ["ops_upgrade_general", "ops_net_guide", "ops_raft_4019"],
        "出差住酒店最多能报多少钱？": ["hr_travel_policy", "hr_meal", "hr_taxi"],
        "KUKA-KR210 报警码 E-0832 排查": ["ind_motor_general", "ind_safety", "ind_power"],
        "公司明年股价会涨到多少？": ["fin_report_2025"],  # 无阈值拒答，硬塞无关块导致幻觉
    }
    pure_bm25_preds = {
        "报 ERR-4019 Raft 超时怎么修？": ["ops_raft_4019", "ops_upgrade_general"],
        "出差住酒店最多能报多少钱？": ["hr_taxi", "hr_meal", "fin_report_2025"],  # 漏同义词
        "KUKA-KR210 报警码 E-0832 排查": ["ind_kuka_0832", "ind_motor_general"],
        "公司明年股价会涨到多少？": [],
    }
    hybrid_rerank_preds = {
        "报 ERR-4019 Raft 超时怎么修？": ["ops_raft_4019", "ops_upgrade_general"],
        "出差住酒店最多能报多少钱？": ["hr_travel_policy", "hr_meal"],
        "KUKA-KR210 报警码 E-0832 排查": ["ind_kuka_0832", "ind_motor_general"],
        "公司明年股价会涨到多少？": [],  # Reranker 低于阈值成功触发拒答
    }

    print("=== Golden Dataset 离线对比评测（K=3）===")
    for name, preds in [
        ("Pure Dense（无拒答阈值）", pure_dense_preds),
        ("Pure BM25", pure_bm25_preds),
        ("Hybrid + RRF + Rerank", hybrid_rerank_preds),
    ]:
        metrics = evaluate_retriever(golden_set, preds, k=3)
        print(f"  {name:24s} -> {metrics}")
