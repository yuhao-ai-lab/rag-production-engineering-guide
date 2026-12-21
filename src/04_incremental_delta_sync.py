"""
04. 企业级 RAG 文档增量更新（Delta Sync）完整可运行引擎

基于 SQLite Manifest 状态表 + 三级内容指纹：
- L1 文档级指纹 (file_sha256): 未变文档直接跳过 (0 成本)
- L2 权限/元数据分离 (acl_hash): 仅权限变更时热更 Payload (0 Embedding 成本)
- L3 Chunk 级集合差集 (Set Diff):
    * New ∩ Old -> 复用旧向量，仅按需轻量更新 chunk_index / ACL
    * New - Old -> 仅对新增/改动块调用 Embedding，且先写入新块（防查询真空）
    * Old - New -> 新块落库后再精准删除失效旧块（彻底消灭“幽灵旧块”）

运行方式：
    python3 src/04_incremental_delta_sync.py
"""

from __future__ import annotations

import hashlib
import math
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


@dataclass
class ParsedChunk:
    section_path: str
    text: str
    page_num: int


class ManifestDB:
    """独立的状态真相源（生产环境可直接替换为 PostgreSQL）。"""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                doc_hash TEXT NOT NULL,
                acl_hash TEXT NOT NULL,
                version INTEGER NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_chunks (
                doc_id TEXT NOT NULL,
                chunk_hash TEXT NOT NULL,
                point_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                PRIMARY KEY (doc_id, chunk_hash)
            )
            """
        )
        self.conn.commit()

    def get_document(self, doc_id: str) -> Tuple[str, str, int] | None:
        cur = self.conn.execute(
            "SELECT doc_hash, acl_hash, version FROM documents WHERE doc_id = ?",
            (doc_id,),
        )
        return cur.fetchone()

    def get_chunks_map(self, doc_id: str) -> Dict[str, str]:
        cur = self.conn.execute(
            "SELECT chunk_hash, point_id FROM document_chunks WHERE doc_id = ?",
            (doc_id,),
        )
        return {row[0]: row[1] for row in cur.fetchall()}

    def update_acl_only(self, doc_id: str, new_acl_hash: str) -> None:
        self.conn.execute(
            "UPDATE documents SET acl_hash = ? WHERE doc_id = ?",
            (new_acl_hash, doc_id),
        )
        self.conn.commit()

    def commit_document(
        self,
        doc_id: str,
        doc_hash: str,
        acl_hash: str,
        new_version: int,
        chunk_records: Sequence[Tuple[str, str, int]],
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO documents (doc_id, doc_hash, acl_hash, version)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    doc_hash = excluded.doc_hash,
                    acl_hash = excluded.acl_hash,
                    version = excluded.version
                """,
                (doc_id, doc_hash, acl_hash, new_version),
            )
            self.conn.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))
            self.conn.executemany(
                """
                INSERT INTO document_chunks (doc_id, chunk_hash, point_id, chunk_index)
                VALUES (?, ?, ?, ?)
                """,
                [(doc_id, c_hash, pid, idx) for c_hash, pid, idx in chunk_records],
            )

    def delete_document(self, doc_id: str) -> List[str]:
        old_pids = list(self.get_chunks_map(doc_id).values())
        with self.conn:
            self.conn.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))
            self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return old_pids


class MockEmbedder:
    """确定性轻量向量化器（统计真实 Embedding API 调用次数）。"""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.total_chunks_embedded = 0

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        self.total_chunks_embedded += len(texts)
        vectors: List[List[float]] = []
        for t in texts:
            digest = hashlib.sha256(t.encode("utf-8")).digest()
            raw = [(digest[i] / 255.0) - 0.5 for i in range(self.dim)]
            norm = math.sqrt(sum(x * x for x in raw)) or 1.0
            vectors.append([x / norm for x in raw])
        return vectors


class InMemoryHybridStore:
    """模拟支持 Dense + BM25 + Payload 热更新的一体化混合向量库（如 Qdrant / Milvus 2.5）。"""

    def __init__(self) -> None:
        self.points: Dict[str, Dict[str, object]] = {}

    def upsert_points(self, items: Sequence[Dict[str, object]]) -> None:
        for item in items:
            self.points[str(item["id"])] = dict(item)

    def update_point_metadata(self, point_id: str, metadata: Dict[str, object]) -> None:
        if point_id in self.points:
            self.points[point_id]["metadata"] = dict(metadata)

    def update_metadata_by_doc(self, doc_id: str, updates: Dict[str, object]) -> int:
        updated = 0
        for p in self.points.values():
            meta = p["metadata"]
            assert isinstance(meta, dict)
            if meta.get("doc_id") == doc_id:
                meta.update(updates)
                updated += 1
        return updated

    def delete_points(self, point_ids: Sequence[str]) -> None:
        for pid in point_ids:
            self.points.pop(pid, None)

    def count_by_doc(self, doc_id: str) -> int:
        return sum(
            1
            for p in self.points.values()
            if isinstance(p["metadata"], dict) and p["metadata"].get("doc_id") == doc_id
        )


def simple_paragraph_chunker(raw_text: str) -> List[ParsedChunk]:
    """按空行切分段落并追踪 Markdown 标题路径。"""
    current_sec = "根目录"
    chunks: List[ParsedChunk] = []
    for para in raw_text.strip().split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if para.startswith("#"):
            current_sec = para.lstrip("#").strip()
            continue
        chunks.append(ParsedChunk(section_path=current_sec, text=para, page_num=len(chunks) + 1))
    return chunks


class IncrementalSyncEngine:
    """生产级 L1/L2/L3 三级指纹增量同步引擎。"""

    def __init__(
        self,
        manifest: ManifestDB,
        embedder: MockEmbedder,
        store: InMemoryHybridStore,
    ) -> None:
        self.manifest = manifest
        self.embedder = embedder
        self.store = store

    def sync_document(
        self, doc_id: str, raw_text: str, acl_roles: Sequence[str]
    ) -> Dict[str, object]:
        new_doc_hash = sha256_str(raw_text)
        sorted_roles = sorted(set(acl_roles))
        new_acl_hash = sha256_str(",".join(sorted_roles))

        old_doc = self.manifest.get_document(doc_id)

        # L1: 文档指纹完全一致 -> 检查是否仅改了权限
        if old_doc and old_doc[0] == new_doc_hash:
            if old_doc[1] == new_acl_hash:
                return {"status": "skipped", "reused": 0, "embedded": 0, "deleted": 0}
            # L2: 仅权限变更 -> 0 Embedding 成本直接热更 Payload
            touched = self.store.update_metadata_by_doc(doc_id, {"acl_roles": sorted_roles})
            self.manifest.update_acl_only(doc_id, new_acl_hash)
            return {
                "status": "acl_updated_only",
                "reused": touched,
                "embedded": 0,
                "deleted": 0,
            }

        # 正文新增或修改 -> 解析切块并生成 L3 内容指纹
        parsed = simple_paragraph_chunker(raw_text)
        new_chunks_by_hash: Dict[str, Tuple[int, ParsedChunk]] = {}
        for idx, c in enumerate(parsed):
            c_hash = sha256_str(f"{c.section_path}\n{c.text}")
            while c_hash in new_chunks_by_hash:
                c_hash = sha256_str(f"{c_hash}#dup#{idx}")
            new_chunks_by_hash[c_hash] = (idx, c)

        old_map = self.manifest.get_chunks_map(doc_id)
        old_hashes: Set[str] = set(old_map.keys())
        new_hashes: Set[str] = set(new_chunks_by_hash.keys())

        to_add = new_hashes - old_hashes
        to_delete = old_hashes - new_hashes
        to_reuse = new_hashes & old_hashes

        next_version = (old_doc[2] + 1) if old_doc else 1
        committed_records: List[Tuple[str, str, int]] = []

        # 1) 仅对新增/修改块批量调 Embedding 并写入（先写新块，消除查询真空期）
        if to_add:
            ordered_add = sorted(to_add, key=lambda h: new_chunks_by_hash[h][0])
            texts = [
                f"[{new_chunks_by_hash[h][1].section_path}]\n{new_chunks_by_hash[h][1].text}"
                for h in ordered_add
            ]
            vectors = self.embedder.embed_batch(texts)
            payloads = []
            for h, vec in zip(ordered_add, vectors):
                idx, chunk = new_chunks_by_hash[h]
                pid = str(uuid.uuid4())
                payloads.append(
                    {
                        "id": pid,
                        "vector": vec,
                        "text": chunk.text,
                        "metadata": {
                            "doc_id": doc_id,
                            "doc_version": next_version,
                            "section_path": chunk.section_path,
                            "chunk_index": idx,
                            "acl_roles": sorted_roles,
                        },
                    }
                )
                committed_records.append((h, pid, idx))
            self.store.upsert_points(payloads)

        # 2) 未变动块直接复用旧向量，仅轻量刷新序号/版本号/ACL
        for h in to_reuse:
            idx, chunk = new_chunks_by_hash[h]
            pid = old_map[h]
            self.store.update_point_metadata(
                pid,
                {
                    "doc_id": doc_id,
                    "doc_version": next_version,
                    "section_path": chunk.section_path,
                    "chunk_index": idx,
                    "acl_roles": sorted_roles,
                },
            )
            committed_records.append((h, pid, idx))

        # 3) 新块全部就绪后精准清理失效旧块 -> 彻底消灭“幽灵旧块”
        if to_delete:
            self.store.delete_points([old_map[h] for h in to_delete])

        self.manifest.commit_document(
            doc_id=doc_id,
            doc_hash=new_doc_hash,
            acl_hash=new_acl_hash,
            new_version=next_version,
            chunk_records=committed_records,
        )

        return {
            "status": "incremental_synced",
            "version": next_version,
            "reused": len(to_reuse),
            "embedded": len(to_add),
            "deleted": len(to_delete),
        }

    def delete_document(self, doc_id: str) -> Dict[str, object]:
        pids = self.manifest.delete_document(doc_id)
        self.store.delete_points(pids)
        return {"status": "deleted", "deleted": len(pids)}


if __name__ == "__main__":
    engine = IncrementalSyncEngine(ManifestDB(), MockEmbedder(), InMemoryHybridStore())

    v1 = """# 报销制度

差旅住宿：一线城市上限 600 元/晚。

市内交通：实报实销，优先企业聚合打车。

餐饮补贴：每日固定 150 元，随报销单发放。

审批流程：超过 5000 元需总监审批。
"""
    print("1) 初次全量入库 (4 个段落):", engine.sync_document("doc_hr", v1, ["all"]))
    print("2) 重复同步未变文件 (L1跳过):", engine.sync_document("doc_hr", v1, ["all"]))
    print("3) 仅新增可见部门 (L2权限热更):", engine.sync_document("doc_hr", v1, ["all", "finance"]))

    # v2：修改第 1 段金额 + 删掉“餐饮补贴”段落（文档从 4 段缩为 3 段，检验幽灵旧块清理！）
    v2 = """# 报销制度

差旅住宿：一线城市上限调整为 650 元/晚。

市内交通：实报实销，优先企业聚合打车。

审批流程：超过 5000 元需总监审批。
"""
    res_v2 = engine.sync_document("doc_hr", v2, ["all", "finance"])
    print("4) 改1段+删1段 (L3 Diff 复用2段/只算1段/删2旧块):", res_v2)
    print(
        f"   库中实际剩余 Chunk 数: {engine.store.count_by_doc('doc_hr')} (绝无幽灵旧块残留！)"
    )
    print(f"   累计 Embedding 调用总块数: {engine.embedder.total_chunks_embedded} (若全量重建需 11 块)")
