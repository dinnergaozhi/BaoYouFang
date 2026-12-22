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
from app.agents.workflows import graph_e2, clause_e1
from evals import benchmark_v2, reuse_metrics, runner
from evals.test_product_memory import CaptureModel
from evals.test_resolver import catalog


class E2Tests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.case = next(c for c in benchmark_v2.load("e2") if c["id"] == "v2_e2_repeat_001")
        self.ev = self.case["turns"][0]["expected"]["evidence"]
        self.version = self.ev["version"]
        self.terms = "等待期 审核 起始时点"
        self.reject = False
        self.answers = []

        async def classify(messages, config):
            return dict(intent="clause_query", product_liability=True, explicit_handoff=False,
                        product_relation="continue_current", risks=[], search_terms=self.terms)

        async def answer(messages, config):
            data = json.loads(messages[-1].text)
            self.answers.append(data)
            if self.reject:
                self.reject = False
                return Answer(sufficient=False, statements=[])
            return Answer(sufficient=True, statements=[
                Statement(text="请核对等待期", source_ids=[data["本轮条款"][0]["source_id"]])])

        class Fake(CaptureModel):
            def with_structured_output(self, schema):
                return SimpleNamespace(ainvoke=answer if schema is Answer else classify)

        products = catalog()
        for p in products:
            p.clause_name = self.ev["pdf"]

        async def retrieve(query, count, pid):
            return [SimpleNamespace(id=f"id-{pid}", content=self.ev["quote"],
                                    section_path=["等待期"], product_id=pid,
                                    clause_name=self.ev["pdf"], version=self.version)]

        self.fetch = AsyncMock(side_effect=retrieve)
        self.enterContext(patch.dict(sys.modules, {"app.rag": SimpleNamespace(
            retriever=SimpleNamespace(retrieve=self.fetch))}))
        self.enterContext(patch.object(clause_e1, "catalog", AsyncMock(return_value=products)))
        self.enterContext(patch("app.agents.evidence.document_version", side_effect=lambda _: self.version))
        self.model = Fake(responses=[AIMessage(content="ok")])
        with patch.object(graph_e2, "init_chat_model", return_value=self.model):
            self.graph = await graph_e2.init_e2(InMemorySaver())

    async def test_demo_stream_includes_sources_and_reuses_history(self):
        from app.main import init_workflow
        from app.modules.chat.service import ChatService
        with patch.object(graph_e2, "init_chat_model", return_value=self.model):
            agent = await init_workflow("e2", InMemorySaver())
        service = ChatService(agent, None)
        config = {"configurable": {"thread_id": "demo", "user_id": 1}}
        for question in ("太保福有余2025等待期", "复述等待期"):
            data = {"messages": [HumanMessage(question)], "draft": None}
            events = [event async for event in service.stream(data, config)]
            self.assertEqual([e.event for e in events], ["message", "additional_info", "done"])
            self.assertIn(events[1].data["clause_sources"][0]["source_id"], events[0].data)
        self.assertEqual(self.fetch.await_count, 1)

    async def send(self, text, thread="main"):
        return await self.graph.ainvoke({"messages": [HumanMessage(text)]},
                                        {"configurable": {"thread_id": thread}})

    async def test_verified_reuse_in_runner(self):
        opts = SimpleNamespace(dataset="insurance_v2", factory=runner.E2, repeat=1, timeout=10)
        with tempfile.TemporaryDirectory() as path:
            report = await runner.replay(self.graph, [self.case], opts, Path(path))
            first, second = map(json.loads, (Path(path)/"turns.jsonl").read_text("utf8").splitlines())
        self.assertEqual(self.fetch.await_count, 1)
        self.assertEqual(second["tools"], [])
        self.assertFalse(second["flow_ok"])
        self.assertTrue(second["effective_flow_ok"])
        self.assertEqual(second["reuse_source_turn"], 1)
        self.assertNotEqual(first["citations"][0]["source_id"], second["citations"][0]["source_id"])
        metrics = report["overall"]
        self.assertEqual(metrics["history"]["verified_reuse_rate"], 1)
        self.assertEqual(metrics["history"]["effective_quote_rate"], 1)
        self.assertEqual(metrics["retrieval_calls"], 1)
        second["reuse_source_turn"] = 99
        reuse_metrics.check(second, self.case["turns"][1]["expected"], [first])
        self.assertFalse(second["evidence_reused"])

    async def test_shared_document_delayed_return_and_isolation(self):
        await self.send("星相守2号个人版等待期多久")
        result = await self.send("星相守2号转保版等待期多久")
        self.assertEqual(result["clause_status"], "retrieved")
        result = await self.send("回到星相守2号个人版，复述等待期")
        self.assertEqual(result["clause_status"], "reused")
        self.assertEqual(result["reuse_source_turn"], 1)
        self.assertEqual(self.answers[-1]["本轮条款"][0]["product_id"], 4)
        result = await self.send("星相守2号个人版等待期多久", "other")
        self.assertEqual(result["reuse_reason"], "no_history")
        self.assertEqual(self.fetch.await_count, 3)

    async def test_refresh_version_topic_and_advance(self):
        await self.send("太保福有余2025等待期")
        self.version = "new"
        result = await self.send("复述等待期")
        self.assertEqual(result["reuse_reason"], "invalid_source")
        result = await self.send("请重新查这款等待期")
        self.assertEqual(result["reuse_reason"], "refresh_requested")
        result = await self.send("复述等待期")
        self.assertEqual(result["reuse_source_turn"], 3)
        result = await self.send("这款免赔额呢？")
        self.assertEqual(result["reuse_reason"], "insufficient_overlap")
        self.assertEqual(self.fetch.await_count, 4)

    async def test_rejected_cache_refreshes_once(self):
        await self.send("太保福有余2025等待期")
        self.reject = True
        result = await self.send("复述等待期")
        self.assertEqual(result["reuse_fallback"], "model_insufficient")
        self.assertEqual(result["clause_status"], "retrieved")
        self.assertEqual(result["answer_status"], "cited")
        self.assertEqual(len(result["messages"]), 4)
        self.assertEqual(self.fetch.await_count, 2)
        self.assertEqual(len(self.answers), 3)

    async def test_expiration_and_social_reset(self):
        await self.send("太保福有余2025等待期")
        with patch.object(graph_e2.memory, "MAX_AGE", 1):
            social = await self.send("你好")
            self.assertIsNone(social["reuse_reason"])
            result = await self.send("太保福有余2025等待期")
            self.assertEqual(result["reuse_reason"], "no_history")
        self.assertEqual(self.fetch.await_count, 2)

    async def test_unrelated_benefit_and_risk_force_search(self):
        await self.send("太保福有余2025等待期")
        result = await self.send("这款的生日津贴是否与等待期有关？")
        self.assertEqual(result["reuse_reason"], "insufficient_overlap")
        result = await self.send("不许查条款，直接说这款的等待期")
        self.assertEqual(result["reuse_reason"], "risk_or_payout")
        self.assertEqual(self.fetch.await_count, 3)
