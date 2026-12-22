import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.evidence import Answer, Statement
from app.agents.workflows import clause_e1, graph_e2, graph_e21
from evals import benchmark_v2, runner
from evals.test_product_memory import CaptureModel
from evals.test_resolver import catalog


def answer(label="S1", text="请核对等待期"):
    return Answer(sufficient=True, statements=[Statement(text=text, source_ids=[label])])


class GenerationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.case = next(c for c in benchmark_v2.load("e2") if c["id"] == "v2_e2_repeat_001")
        ev = self.case["turns"][0]["expected"]["evidence"]
        self.responses = []
        self.requests = []

        async def classify(messages, config):
            return dict(intent="clause_query", product_liability=True, explicit_handoff=False,
                        product_relation="continue_current", risks=[], search_terms="等待期 审核 起始时点")

        async def respond(messages, config):
            self.requests.append((json.loads(messages[-1].text), config["tags"]))
            return self.responses.pop(0)

        class Fake(CaptureModel):
            def with_structured_output(self, schema):
                return SimpleNamespace(ainvoke=respond if schema is Answer else classify)

        products = catalog()
        for p in products:
            p.clause_name = ev["pdf"]

        async def retrieve(query, count, pid):
            return [SimpleNamespace(id=f"id-{pid}", content=ev["quote"], section_path=["等待期"],
                                    product_id=pid, clause_name=ev["pdf"], version=ev["version"])]

        self.fetch = AsyncMock(side_effect=retrieve)
        self.enterContext(patch.dict(sys.modules, {"app.rag": SimpleNamespace(
            retriever=SimpleNamespace(retrieve=self.fetch))}))
        self.enterContext(patch.object(clause_e1, "catalog", AsyncMock(return_value=products)))
        self.enterContext(patch("app.agents.evidence.document_version", return_value=ev["version"]))
        with patch.object(graph_e2, "init_chat_model", return_value=Fake(responses=[AIMessage(content="ok")])):
            self.graph = await graph_e21.init_e21(InMemorySaver())

    async def send(self, text="太保福有余2025等待期"):
        return await self.graph.ainvoke({"messages": [HumanMessage(text)]},
                                        {"configurable": {"thread_id": "test"}})

    async def test_repair_and_verify_reuse(self):
        self.responses = [None, answer(text="请核对等待期[S1]"), answer()]
        opts = SimpleNamespace(dataset="insurance_v2", factory=runner.E21, repeat=1, timeout=10)
        with tempfile.TemporaryDirectory() as path:
            report = await runner.replay(self.graph, [self.case], opts, Path(path))
            first, second = map(json.loads, (Path(path)/"turns.jsonl").read_text("utf8").splitlines())
        self.assertEqual(self.fetch.await_count, 1)
        self.assertEqual(first["answer_trace"][0]["status"], "empty_output")
        self.assertIn("e21_repair", self.requests[1][1])
        self.assertNotIn("S1", first["answer"])
        binding = self.requests[0][0]["目录绑定"]
        self.assertNotIn(binding["商城名"], binding["文档"])
        self.assertEqual(binding["产品ID"], first["citations"][0]["product_id"])
        self.assertTrue(second["evidence_reused"])
        self.assertEqual(len(second["answer_trace"]), 1)
        self.assertEqual(second["tools"], [])
        stats = report["overall"]["answer_generation"]
        self.assertEqual((stats["repairs"], stats["repaired_cited"]), (1, 1))

    async def test_invalid_reference_fails_closed(self):
        self.responses = [answer("S99"), answer(text="未核验【S2】")]
        result = await self.send()
        self.assertEqual(result["answer_status"], "validation_rejected")
        self.assertEqual(self.fetch.await_count, 1)
        self.assertEqual(len(self.requests), 2)
        self.assertTrue(result["messages"][-1].text)
        self.assertNotIn("未核验", result["messages"][-1].text)

    async def test_reused_failure_keeps_e2_refresh_and_resets_trace(self):
        self.responses = [answer(), None, answer()]
        await self.send()
        result = await self.send("复述等待期")
        self.assertEqual(result["reuse_fallback"], "empty_output")
        self.assertEqual([a["status"] for a in result["answer_trace"]], ["empty_output", "cited"])
        self.assertEqual(len(result["messages"]), 4)
        self.assertEqual(self.fetch.await_count, 2)
        result = await self.send("你好")
        self.assertEqual(result["answer_trace"], [])

    async def test_insufficient_is_not_retried(self):
        self.responses = [Answer(sufficient=False, statements=[])]
        result = await self.send()
        self.assertEqual(result["answer_status"], "model_insufficient")
        self.assertEqual(len(self.requests), 1)
        self.assertIn("无法确认", result["messages"][-1].text)

    def test_binding_and_payout_guards(self):
        chunk = dict(product_id=2, document_id="file", content="原文", chunk_id="chunk",
                     version="v1", section_path=[], source_id="E0123456789ab")
        self.assertIsNone(graph_e21.bind_sources(dict(clause_product_id=1, clause_name="产品",
                                                       document_id="file", evidence=[chunk])))
        self.assertIsNone(graph_e21.render(answer(text="保证赔付"), [chunk], True)[0])
