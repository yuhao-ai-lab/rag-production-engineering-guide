"""全量单元测试：确保所有教程配套示例代码逻辑正确、零依赖直接可运行。"""

import importlib.util
import pathlib
import sys
import unittest

SRC_DIR = pathlib.Path(__file__).resolve().parent.parent / "src"


def load_module(filename: str):
    path = SRC_DIR / filename
    mod_name = "rag_mod_" + filename.replace(".py", "")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestRAGProductionModules(unittest.TestCase):
    def test_vector_equivalence_and_ivf(self):
        m = load_module("01_vector_similarity_and_ann.py")
        a = m.l2_normalize([1.0, 2.0, 3.0])
        b = m.l2_normalize([2.0, 1.0, 4.0])
        cos = m.cosine_similarity(a, b)
        dot = m.dot_product(a, b)
        l2_equiv = 1.0 - 0.5 * (m.l2_distance(a, b) ** 2)
        self.assertAlmostEqual(cos, dot, places=6)
        self.assertAlmostEqual(cos, l2_equiv, places=6)

        ivf = m.SimpleIVFIndex(nlist=4, seed=1)
        vecs = [m.l2_normalize([float(i + 1), float((i * 3) % 7 + 1), 1.0]) for i in range(40)]
        ivf.build(vecs)
        hits, scanned = ivf.search(vecs[0], top_k=3, nprobe=4)
        self.assertIn(0, hits)
        self.assertGreater(scanned, 0)

    def test_small_to_big_chunker_keeps_table_atomic(self):
        m = load_module("02_small_to_big_chunker.py")
        parents, children = m.structure_aware_parent_child_chunk(
            "doc1", "2026差旅制度", m.SAMPLE_POLICY_MD, child_max_chars=90, child_overlap=15
        )
        self.assertGreaterEqual(len(parents), 2)
        table_chunks = [c for c in children if c.is_table]
        self.assertEqual(len(table_chunks), 1)
        self.assertIn("一线城市", table_chunks[0].text)
        self.assertIn("其他城市", table_chunks[0].text)
        self.assertTrue(all(c.parent_id in parents for c in children))
        self.assertTrue(all("[2026差旅制度" in c.embed_text for c in children))

    def test_hybrid_bm25_rrf_acl_and_rejection(self):
        m = load_module("03_hybrid_bm25_rrf_rerank.py")
        docs = [
            m.DocRecord("d_err", "触发 ERR-4019 Raft 超时故障修复指南", {"eng"}, [0.8, 0.2]),
            m.DocRecord("d_gen", "集群升级一般注意事项和超时说明", {"eng"}, [0.95, 0.05]),
            m.DocRecord("d_sec", "高管薪酬机密方案", {"exec"}, [0.1, 0.99]),
        ]
        bm25 = m.BM25Index(docs, custom_terms=["ERR-4019", "Raft"])
        d_res = m.dense_search(docs, [0.95, 0.05], {"eng"})
        b_res = bm25.search("ERR-4019 Raft 怎么处理", {"eng"})
        fused = m.rrf_fusion([d_res, b_res], weights=[1.0, 1.5])
        self.assertEqual(fused[0][0], "d_err")
        self.assertNotIn("d_sec", [doc_id for doc_id, _ in fused])

        doc_map = {d.doc_id: d for d in docs}
        rej = m.rerank_with_rejection("今天天气如何", ["d_err", "d_gen"], doc_map, m._demo_cross_encoder)
        self.assertEqual(rej["status"], "REJECTED_OUT_OF_DOMAIN")

    def test_incremental_delta_sync_eliminates_ghost_chunks(self):
        m = load_module("04_incremental_delta_sync.py")
        engine = m.IncrementalSyncEngine(m.ManifestDB(), m.MockEmbedder(), m.InMemoryHybridStore())
        v1 = "# 政策\n\n段落A\n\n段落B\n\n段落C\n\n段落D"
        r1 = engine.sync_document("doc1", v1, ["all"])
        self.assertEqual(r1["embedded"], 4)
        self.assertEqual(engine.store.count_by_doc("doc1"), 4)

        # L1 未变跳过
        r2 = engine.sync_document("doc1", v1, ["all"])
        self.assertEqual(r2["status"], "skipped")
        self.assertEqual(engine.embedder.total_chunks_embedded, 4)

        # L2 仅改权限 -> 0 embedding
        r3 = engine.sync_document("doc1", v1, ["all", "hr"])
        self.assertEqual(r3["status"], "acl_updated_only")
        self.assertEqual(engine.embedder.total_chunks_embedded, 4)

        # L3 改 1 段 + 删 1 段（总块数 4 -> 3），验证无幽灵旧块且复用 2 段旧向量
        v2 = "# 政策\n\n段落A-新版\n\n段落B\n\n段落C"
        r4 = engine.sync_document("doc1", v2, ["all", "hr"])
        self.assertEqual(r4["reused"], 2)
        self.assertEqual(r4["embedded"], 1)
        self.assertEqual(r4["deleted"], 2)
        self.assertEqual(engine.store.count_by_doc("doc1"), 3)
        self.assertEqual(engine.embedder.total_chunks_embedded, 5)

        # 删除文档 -> 彻底清空
        r5 = engine.delete_document("doc1")
        self.assertEqual(r5["deleted"], 3)
        self.assertEqual(engine.store.count_by_doc("doc1"), 0)

    def test_eval_metrics(self):
        m = load_module("05_rag_eval_metrics.py")
        cases = [
            m.EvalCase("q1", {"a"}),
            m.EvalCase("q2", set()),
        ]
        res = m.evaluate_retriever(cases, {"q1": ["b", "a"], "q2": []}, k=2)
        self.assertEqual(res["Recall@2"], 1.0)
        self.assertEqual(res["MRR"], 0.5)
        self.assertEqual(res["RejectionAcc"], 1.0)


if __name__ == "__main__":
    unittest.main()
