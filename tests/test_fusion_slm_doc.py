"""Regression tests for weighted RRF, Min-Max fusion, SLM expansion across modes,
expanded/phrase highlights, dynamic KWIC snippets, and zero-RAM docid maps.
"""

import json
import math
from pathlib import Path
import tempfile
import unittest

from contracts.api import RESPONSE_JSON_SCHEMA, SearchRequest
from contracts.retrieval import EmbeddingSpec, RetrievalConfig, VectorManifest, VectorRecord, corpus_fingerprint
from online.docid_map import DiskDocIdMap, build_docid_map
from online.engine import SearchEngine
from online.expanders import SLMExpander
from online.fusion import minmax_fusion, rrf
from online.memory_index import MemoryIndex
from online.vector_index import MemoryVectorIndex
from tests.test_hybrid import FakeEncoder, _check_schema


CORPUS = [
    {"doc_id": "doc-0", "title": "导语标题", "text": "phone water repair guide"},
    {"doc_id": "doc-1", "title": "", "text": "device liquid damage rescue"},
    {"doc_id": "doc-2", "title": "长文测试", "text": ("前缀导语内容" * 45) + "核心关键答案：秦山核电成功生产医用同位素并投入临床应用。"},
]


class FusionSlmDocTests(unittest.TestCase):
    def _make_engine(self, slm_expander=None, config=None):
        reader = MemoryIndex.from_corpus(CORPUS)
        encoder = FakeEncoder()
        manifest = VectorManifest(
            corpus_fingerprint(reader), reader.n_docs, encoder.spec,
            "test-collection", backend="memory-exact",
        )
        records = [
            VectorRecord(i, d["doc_id"], v)
            for i, (d, v) in enumerate(zip(CORPUS, encoder.encode_documents([d["text"] for d in CORPUS])))
        ]
        vectors = MemoryVectorIndex(manifest, records)
        return SearchEngine(reader, encoder, vectors, config=config, slm_expander=slm_expander)

    def test_weighted_rrf_and_endpoint_limits(self):
        equal = rrf([[0, 1], [1, 2]], c=60.0)
        explicit_equal = rrf([[0, 1], [1, 2]], c=60.0, weights=[1.0, 1.0])
        self.assertEqual(equal, explicit_equal)
        lex_only = rrf([[0, 1], [2]], c=60.0, weights=[1.0, 0.0])
        self.assertEqual([d for d, _ in lex_only], [0, 1])
        heavy_dense = rrf([[0, 1], [1, 0]], c=10.0, weights=[1.0, 5.0])
        self.assertEqual(heavy_dense[0][0], 1)

    def test_minmax_fusion_preserves_exact_single_branch_endpoints(self):
        lex = [(2, 12.5), (0, 4.2), (1, 0.1)]
        dense = [(1, 0.92), (0, 0.61), (2, 0.55)]
        at_zero = minmax_fusion([lex, dense], weights=[1.0, 0.0])
        self.assertEqual([d for d, _ in at_zero], [2, 0, 1])
        self.assertTrue(all(score > 0 for _, score in at_zero))
        at_one = minmax_fusion([lex, dense], weights=[0.0, 1.0])
        self.assertEqual([d for d, _ in at_one], [1, 0, 2])
        blended = minmax_fusion([lex, dense], weights=[0.75, 0.25])
        self.assertEqual(len(blended), 3)
        self.assertTrue(all(math.isfinite(s) and s > 0 for _, s in blended))

    def test_slm_expander_works_across_all_four_modes_and_marks_expanded_highlights(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "slm.jsonl"
            cache_file.write_text(
                json.dumps({"query": "phone", "expansion": "liquid rescue"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            slm = SLMExpander(cache_path=cache_file, term_weight=0.35)
            engine = self._make_engine(slm_expander=slm)
            for mode in ("lexical", "dense", "hybrid", "adaptive"):
                resp = engine.search(SearchRequest(query="phone", mode=mode, expander="slm"))
                payload = resp.to_dict()
                _check_schema(payload, RESPONSE_JSON_SCHEMA)
                self.assertTrue(resp.expanded)
                self.assertTrue(all(item["src"] == "slm" for item in resp.expanded))
                self.assertIsNotNone(resp.routing.expansion)
                self.assertEqual(resp.routing.expansion["expander"], "slm")
                self.assertEqual(resp.routing.expansion["phrase"], "liquid rescue")
                self.assertEqual(resp.routing.expansion["expanded_query"], "phone liquid rescue")
            lex_resp = engine.search(SearchRequest(query="phone", mode="lexical", expander="slm"))
            doc1 = next(r for r in lex_resp.results if r.doc_id == "doc-1")
            self.assertTrue(any(h.kind == "expanded" for h in doc1.highlights))

    def test_hybrid_request_supports_weighted_rrf_and_minmax_parameters(self):
        engine = self._make_engine(config=RetrievalConfig(candidate_k=10, rrf_c=60.0))
        resp_mm = engine.search(SearchRequest(
            query="phone", mode="hybrid", fusion="minmax", dense_weight=0.25, k=3,
        ))
        body = resp_mm.to_dict()
        _check_schema(body, RESPONSE_JSON_SCHEMA)
        self.assertEqual(resp_mm.routing.score_kind, "minmax")
        self.assertEqual(resp_mm.routing.fusion["method"], "minmax")
        self.assertAlmostEqual(resp_mm.routing.fusion["alpha_dense"], 0.25)

        resp_wrrf = engine.search(SearchRequest(
            query="phone", mode="hybrid", fusion="rrf", rrf_c=10.0, dense_weight=3.0, k=3,
        ))
        _check_schema(resp_wrrf.to_dict(), RESPONSE_JSON_SCHEMA)
        self.assertEqual(resp_wrrf.routing.score_kind, "rrf")
        self.assertEqual(resp_wrrf.routing.fusion["rrf_c"], 10.0)
        self.assertEqual(resp_wrrf.routing.fusion["w_dense"], 3.0)

    def test_kwic_snippet_window_and_docid_binary_map(self):
        engine = self._make_engine()
        resp = engine.search(SearchRequest(query="医用同位素", mode="lexical"))
        self.assertTrue(resp.results)
        top = resp.results[0]
        self.assertEqual(top.doc_id, "doc-2")
        self.assertGreater(top.snippet_start, 0)
        self.assertIn("医用同位素", top.snippet)

        with tempfile.TemporaryDirectory() as tmp:
            docs_path = Path(tmp) / "docs.jsonl"
            with docs_path.open("w", encoding="utf-8") as out:
                for idx, row in enumerate(CORPUS):
                    out.write(json.dumps({"docid": idx, **row}, ensure_ascii=False) + "\n")
            map_file = build_docid_map(docs_path, len(CORPUS), Path(tmp) / "test.docidmap.bin")
            lookup = DiskDocIdMap(map_file, len(CORPUS))
            try:
                for idx, row in enumerate(CORPUS):
                    self.assertIn(idx, lookup.candidates(row["doc_id"]))
                self.assertEqual(lookup.candidates("nonexistent-doc"), [])
            finally:
                lookup.close()


if __name__ == "__main__":
    unittest.main()
