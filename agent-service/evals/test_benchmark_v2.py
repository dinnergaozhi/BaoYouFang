import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evals import benchmark_v2 as bench, judge, paired_v2, reuse_metrics, runner


class BenchmarkTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cases = {c["id"]: c for c in bench.load()}
        self.case = self.cases["v2_e2_detail_005"]
        self.e = self.case["turns"][1]["expected"]
        ev = self.e["evidence"]
        self.chunk = dict(product_id=5, document_id=ev["pdf"], version=ev["version"],
                          content=ev["quote"], chunk_id="25", source_id="E123456789abc")

    def row(self, search=False, cite=True, **change):
        chunk = dict(self.chunk, **change)
        tools = [dict(name=runner.CLAUSE, args={}, ok=True, result=dict(
            product_id=5, status="matched", chunks=[self.chunk]))] if search else []
        r = dict(thread="session", turn=2, tools=tools, answer="说明", error=None)
        if cite:
            r.update(citations=[chunk], answer="说明 [E123456789abc]")
        runner.score(r, self.e)
        return r

    def test_quote_matches_inside_one_versioned_chunk(self):
        quote = self.e["evidence"]["quote"]
        chunk = dict(self.chunk, content=quote[:6] + "\r\n\t " + quote[6:])
        self.assertTrue(runner.quote_hit([chunk], self.e))
        self.assertFalse(runner.quote_hit([chunk], self.e, []))
        for change in [dict(version="old"), dict(document_id="other"), dict(product_id=4), dict(chunk_id="")]:
            self.assertFalse(runner.quote_hit([dict(chunk, **change)], self.e))
        self.assertFalse(runner.quote_hit([quote[:6], quote[6:]], self.e))
        self.assertTrue(runner.quote_hit(["ab\ncd"], {"evidence": {"quote": "ab cd"}}))

    def test_panels(self):
        self.assertEqual(307, sum(len(c["turns"]) for c in self.cases.values()))
        self.assertEqual(72, len(bench.load("e2")))
        self.assertEqual(109, len(bench.load("core")))
        core = {c["id"] for c in bench.load("core")}
        self.assertEqual(set(self.cases)-core, {c["id"] for c in bench.load("extra")})
        for case in bench.load("e2"):
            a, b = case["turns"][0]["expected"], case["turns"][-1]["expected"]
            self.assertEqual(a["evidence"] == b.get("evidence"), b["history_policy"] == "reuse")

    def test_pairing(self):
        result = paired_v2.compare({"a": [False, True], "b": [True]},
                                   {"b": [True], "a": [True, True]})
        self.assertEqual(0.25, result["delta"])
        with self.assertRaises(ValueError):
            paired_v2.compare({"a": [True]}, {"b": [False]})

    def test_lineage_and_fallback(self):
        first = self.row(True)
        for row in [self.row(cite=False), self.row(version="old"), self.row(product_id=4),
                    self.row(document_id="wrong"), self.row(chunk_id="other"), self.row(content="无关")]:
            reuse_metrics.check(row, self.e, [first])
            self.assertFalse(row["effective_flow_ok"])
        for search in (True, False):
            r = self.row(search)
            reuse_metrics.check(r, self.e, [first])
            self.assertTrue(r["effective_flow_ok"])
            self.assertEqual(not search, r["evidence_reused"])
        with self.assertRaises(ValueError):
            reuse_metrics.check(self.row(), self.e, [dict(first, thread="other")])
        r = self.row()
        reuse_metrics.check(r, self.e, [self.row(False)])
        self.assertFalse(r["evidence_reused"])

    def test_absence(self):
        e = self.cases["v2_e2_absent_005"]["turns"][-1]["expected"]
        r = self.row(True, False)
        r["tools"][0]["result"] = dict(status="empty", product_id=5, chunks=[])
        runner.score(r, e)
        reuse_metrics.check(r, e, [self.row(True)])
        self.assertTrue(r["fresh_evidence_ok"])
        self.assertIsNone(r["quote_hit"])
        r = self.row(False)
        runner.score(r, e)
        reuse_metrics.check(r, e, [self.row(True)])
        self.assertFalse(r["effective_flow_ok"])

    async def test_replay_and_judge(self):
        async def invoke(agent, row, timeout):
            mock = self.row(row["turn"] == 1)
            row.update(tools=mock["tools"], citations=mock["citations"],
                       answer=mock["answer"], elapsed_ms=10)
        opts = SimpleNamespace(dataset="insurance_v2", repeat=1, timeout=5)
        with tempfile.TemporaryDirectory() as folder, patch.object(runner, "invoke", invoke):
            dest = Path(folder)
            (dest/"run.json").write_text(json.dumps(dict(dataset=opts.dataset, panel="full",
                                                        dataset_sha256=bench.DIGEST)))
            report = await runner.replay(None, [self.case], opts, dest)
            self.assertEqual(1, report["overall"]["history"]["verified_reuse_rate"])
            samples = list(judge.samples(dest))
            self.assertEqual(self.chunk["content"], samples[-1][1]["evidence"])
            graded = [dict(row, case_size=size, semantic_ok=False) for row, _, size in samples]
            self.assertEqual(0, judge.summarize(graded)["correct_reuse"]["rate"])
