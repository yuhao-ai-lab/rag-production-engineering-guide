"""
03. 生产级混合检索漏斗实战：
- 中文/英文 BM25（支持挂载企业专有名词/错误码自定义词典）
- 稠密向量检索 (Dense Vector) + ACL 权限前置过滤 (Pre-filtering)
- RRF (Reciprocal Rank Fusion) 无量纲多路融合
- Cross-Encoder 重排接口 + 分数阈值拒答护栏（防止库外问题胡说八道）

运行方式：
    python3 src/03_hybrid_bm25_rrf_rerank.py
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass
class DocRecord:
    doc_id: str
    text: str
    allowed_roles: Set[str]
    dense_vector: List[float]


def tokenize_with_custom_dict(text: str, custom_terms: Iterable[str] = ()) -> List[str]:
    """
    轻量中英混合分词器：
    1. 优先锁定企业自定义专有名词、型号和错误码（如 ERR-4019、KUKA-KR210）；
    2. 英文/数字串按完整词保留；
    3. 中文采用单字 + 二元词组 (Bigram) 提升无外置分词库时的召回精度。
    """
    text_lower = text.lower()
    tokens: List[str] = []

    # 1. 优先抽取自定义专业词典（防止错误码/型号被拆碎）
    for term in sorted(custom_terms, key=len, reverse=True):
        t_low = term.lower()
        if t_low in text_lower:
            count = text_lower.count(t_low)
            tokens.extend([t_low] * count)

    # 2. 抽取英文/数字/连字符标识符
    for m in re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text_lower):
        tokens.append(m)

    # 3. 抽取中文字符及 Bigram
    for cn_seq in re.findall(r"[\u4e00-\u9fff]+", text_lower):
        tokens.extend(list(cn_seq))
        for i in range(len(cn_seq) - 1):
            tokens.append(cn_seq[i : i + 2])

    return tokens


class BM25Index:
    """标准 Okapi BM25 稀疏检索引擎（k1=1.5, b=0.75）。"""

    def __init__(
        self,
        docs: Sequence[DocRecord],
        custom_terms: Iterable[str] = (),
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.docs = list(docs)
        self.custom_terms = list(custom_terms)
        self.k1 = k1
        self.b = b
        self.doc_tf: List[Counter[str]] = []
        self.doc_len: List[int] = []
        self.df: Counter[str] = Counter()

        for d in self.docs:
            toks = tokenize_with_custom_dict(d.text, self.custom_terms)
            tf = Counter(toks)
            self.doc_tf.append(tf)
            self.doc_len.append(len(toks))
            for term in tf:
                self.df[term] += 1

        self.avgdl = sum(self.doc_len) / max(1, len(self.doc_len))

    def search(self, query: str, user_roles: Set[str], top_k: int = 10) -> List[Tuple[str, float]]:
        q_tokens = set(tokenize_with_custom_dict(query, self.custom_terms))
        n_docs = len(self.docs)
        scores: List[Tuple[str, float]] = []

        for idx, doc in enumerate(self.docs):
            # 强制前置权限过滤（Pre-filtering）
            if not (doc.allowed_roles & user_roles):
                continue
            score = 0.0
            tf_map = self.doc_tf[idx]
            dl = self.doc_len[idx]
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self.df[term]
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0:
                scores.append((doc.doc_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


def dense_search(
    docs: Sequence[DocRecord],
    query_vec: Sequence[float],
    user_roles: Set[str],
    top_k: int = 10,
) -> List[Tuple[str, float]]:
    """带前置 ACL 权限过滤的稠密向量点积检索（假设已 L2 归一化）。"""
    results: List[Tuple[str, float]] = []
    for doc in docs:
        if not (doc.allowed_roles & user_roles):
            continue
        score = sum(a * b for a, b in zip(query_vec, doc.dense_vector))
        results.append((doc.doc_id, score))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def rrf_fusion(
    ranked_lists: Sequence[Sequence[Tuple[str, float]]],
    weights: Optional[Sequence[float]] = None,
    k: int = 60,
) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion：无量纲融合多路检索排名。"""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    fused: Dict[str, float] = {}
    for w, r_list in zip(weights, ranked_lists):
        for rank, (doc_id, _) in enumerate(r_list, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + w / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def rerank_with_rejection(
    query: str,
    candidate_ids: Sequence[str],
    doc_map: Dict[str, DocRecord],
    cross_encoder_fn: Callable[[str, str], float],
    threshold: float = 0.35,
    top_k: int = 3,
) -> Dict[str, object]:
    """
    模拟 Cross-Encoder 精排 + 拒答阈值护栏：
    生产环境中将 cross_encoder_fn 替换为 BGE-Reranker-v2-m3 / Qwen3-Reranker / Cohere Rerank API。
    """
    scored = [
        (doc_id, cross_encoder_fn(query, doc_map[doc_id].text))
        for doc_id in candidate_ids
        if doc_id in doc_map
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    if not scored or scored[0][1] < threshold:
        return {
            "status": "REJECTED_OUT_OF_DOMAIN",
            "top_score": scored[0][1] if scored else 0.0,
            "results": [],
        }
    return {
        "status": "OK",
        "top_score": scored[0][1],
        "results": [(doc_id, score) for doc_id, score in scored[:top_k] if score >= threshold],
    }


def _demo_cross_encoder(query: str, doc_text: str) -> float:
    """轻量演示打分器（模拟字词对齐 + 否定词敏感性）。"""
    q_toks = set(tokenize_with_custom_dict(query, ["ERR-4019", "Raft"]))
    d_toks = set(tokenize_with_custom_dict(doc_text, ["ERR-4019", "Raft"]))
    if not q_toks:
        return 0.0
    overlap = len(q_toks & d_toks) / len(q_toks)
    # 模拟对精准错误码或语义核心词的强对齐
    if "err-4019" in q_toks and "err-4019" in d_toks:
        overlap = min(1.0, overlap + 0.55)
    if ("住宿" in query or "酒店" in query) and "住宿" in doc_text:
        overlap = min(1.0, overlap + 0.45)
    return round(overlap, 4)


if __name__ == "__main__":
    CUSTOM_DICT = ["ERR-4019", "Raft", "KUKA-KR210"]
    # 4 维玩具语义向量：[运维集群, 差旅报销, 高管薪酬机密, 硬件设备]
    CORPUS = [
        DocRecord(
            doc_id="ops_raft_4019",
            text="集群升级后触发 ERR-4019: Raft snapshot timeout，请将 snapshot_timeout 调至 60s 并检查磁盘 IOPS。",
            allowed_roles={"eng", "all"},
            dense_vector=[0.85, 0.05, 0.0, 0.52],
        ),
        DocRecord(
            doc_id="ops_upgrade_general",
            text="集群滚动升级前的一般注意事项：建议先备份元数据并观察网络超时告警。",
            allowed_roles={"eng", "all"},
            dense_vector=[0.96, 0.02, 0.0, 0.28],  # 纯向量里比 ops_raft_4019 更靠近通用升级问句
        ),
        DocRecord(
            doc_id="hr_travel_policy",
            text="员工因公外派住宿费核销标准：一线城市上限 600 元/晚，旺季可特批上浮 20%。",
            allowed_roles={"all"},
            dense_vector=[0.0, 0.99, 0.14, 0.0],
        ),
        DocRecord(
            doc_id="exec_equity_secret",
            text="2026 年度高管期权激励与现金分红机密方案（仅限 VP 及以上查阅）。",
            allowed_roles={"exec_only"},
            dense_vector=[0.0, 0.25, 0.97, 0.0],
        ),
    ]
    doc_map = {d.doc_id: d for d in CORPUS}
    bm25 = BM25Index(CORPUS, custom_terms=CUSTOM_DICT)

    # 场景 1：错误码检索 —— 纯向量把通用文档排第 1，BM25+RRF 把精准错误码排第 1
    q1 = "集群升级报 ERR-4019 Raft 超时怎么处理？"
    q1_vec = [0.95, 0.0, 0.0, 0.31]
    dense_r = dense_search(CORPUS, q1_vec, user_roles={"eng"})
    bm25_r = bm25.search(q1, user_roles={"eng"})
    fused_r = rrf_fusion([dense_r, bm25_r], weights=[1.0, 1.2])
    final_r = rerank_with_rejection(q1, [d for d, _ in fused_r], doc_map, _demo_cross_encoder)

    print("=== 场景 1：错误码混合检索 + RRF + 重排 ===")
    print("  纯 Dense 排名:", dense_r[:2])
    print("  纯 BM25  排名:", bm25_r[:2])
    print("  RRF 融合 排名:", fused_r[:2])
    print("  Rerank   终排:", final_r)

    # 场景 2：权限隔离 —— 实习生搜高管期权，前置过滤直接拦截
    q2 = "高管期权激励方案"
    q2_vec = [0.0, 0.2, 0.98, 0.0]
    intern_fused = rrf_fusion(
        [dense_search(CORPUS, q2_vec, {"all"}), bm25.search(q2, {"all"})]
    )
    print("\n=== 场景 2：实习生越权提问（ACL 前置过滤拦截）===")
    print("  命中候选 ID:", [d for d, _ in intern_fused])
    assert "exec_equity_secret" not in [d for d, _ in intern_fused]

    # 场景 3：库外问题 —— Reranker 阈值拦截触发拒答
    q3 = "今天北京天气适合穿羽绒服吗？"
    q3_vec = [0.25, 0.25, 0.25, 0.25]
    ood_fused = rrf_fusion(
        [dense_search(CORPUS, q3_vec, {"all"}), bm25.search(q3, {"all"})]
    )
    ood_final = rerank_with_rejection(q3, [d for d, _ in ood_fused], doc_map, _demo_cross_encoder)
    print("\n=== 场景 3：知识库外提问（阈值拒答防幻觉）===")
    print("  Rerank 结果:", ood_final)
