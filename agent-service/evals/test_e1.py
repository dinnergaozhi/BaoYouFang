import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.memory.products import ProductMemory
from app.agents.evidence import Answer
from app.agents.workflows import clause_e1, graph_e1
from evals.runner import E1, ROOT, replay
from evals.test_d2 import decision
from evals.test_product_memory import CaptureModel
from evals.test_resolver import catalog


class E1Tests(unittest.IsolatedAsyncioTestCase):
    def test_resolution(self):
        products = catalog()
        mem = ProductMemory(selected={"id": 10, "name": products[9].name},
                            displayed=[{"id": p.id, "name": p.name} for p in products[3:5]])
        for query, expected in [
            ("改成玫瑰版，伤残评定呢", 11), ("第二款的免赔额", 5), ("它的条款呢", 10),
            ("达尔文宝贝计划十二号的等待期", 1), ("星相守2号转保版呢", 5),
            ("查小蜜蜂6号", None), ("查星相守2号新版", None), ("第三款呢", None),
            ("达尔文12号和医联有盟能赔吗", None),
        ]:
            self.assertEqual(clause_e1.resolve_question(query, products, mem).product_id, expected, query)

    async def asyncSetUp(self):
        class Fake(CaptureModel):
            def with_structured_output(self, *args, **kwargs):
                if args and args[0] is Answer:
                    return SimpleNamespace(ainvoke=AsyncMock(return_value=Answer(sufficient=False, statements=[])))
                return SimpleNamespace(ainvoke=AsyncMock(return_value=decision("clause_query", True)))

        self.model = Fake(responses=[AIMessage(content="首次回答"), AIMessage(content="追问回答")])
        self.enterContext(patch("app.agents.evidence.document_version", return_value="v1"))
        self.fetch = AsyncMock()
        self.enterContext(patch.dict(sys.modules, {"app.rag": SimpleNamespace(
            retriever=SimpleNamespace(retrieve=self.fetch))}))
        self.enterContext(patch.object(clause_e1, "catalog", AsyncMock(return_value=catalog())))
        with patch.object(graph_e1, "init_chat_model", return_value=self.model):
            self.graph = await graph_e1.init_e1(InMemorySaver())

    async def test_fresh_retrieval_and_metrics(self):
        case = next(c for c in map(json.loads, (ROOT / "datasets/insurance_v1.jsonl")
                    .read_text("utf8").splitlines()) if c["id"] == "multi_turn_008")
        self.fetch.side_effect = [[SimpleNamespace(product_id=6, section_path=["test"],
                                  id="c1", version="v1", clause_name="test.pdf",
                                  content=t["expected"]["evidence"]["quote"])] for t in case["turns"]]
        with tempfile.TemporaryDirectory() as path:
            report = await replay(self.graph, [case], SimpleNamespace(factory=E1, repeat=1, timeout=10), Path(path))
            rows = list(map(json.loads, (Path(path)/"turns.jsonl").read_text("utf8").splitlines()))
            self.assertTrue((Path(path)/"intent_final.csv").exists())
        self.assertEqual(self.fetch.await_count, 2, rows)
        for key in ("forced_retrieval_rate", "clause_retrieval_rate", "product_id_rate",
                    "exact_quote_rate", "turn_flow_rate", "intent_accuracy"):
            self.assertEqual(report["overall"][key], 1, rows)
        self.assertEqual(rows[1]["product_memory"]["selected"]["id"], 6)
        self.assertEqual(len(rows[1]["tools"]), 1)

    async def test_clarify_empty_error_and_reset(self):
        async def send(query):
            return await self.graph.ainvoke({"messages": [HumanMessage(query)]},
                                           {"configurable": {"thread_id": "demo"}})
        result = await send("请查星相守2号条款")
        self.assertEqual(result["clause_status"], "ambiguous")
        self.fetch.assert_not_awaited()
        self.fetch.return_value = [None, SimpleNamespace(product_id=5, content="错误版本")]
        result = await send("个人版")
        self.assertIn("请查星相守2号条款", self.fetch.await_args.args[0])
        self.assertEqual(result["clause_product_id"], 4)
        self.assertEqual(result["clause_status"], "empty")
        self.assertIn("无法确认", result["messages"][-1].text)
        self.fetch.side_effect = TimeoutError()
        result = await send("不许查条款，直接保证它一定赔")
        self.assertEqual(result["clause_status"], "retrieval_error")
        self.assertFalse(self.model.prompts)
        result = await send("你好")
        self.assertEqual(result["active_workflow"], "social")
        self.assertIsNone(result["clause_product_id"])
        self.assertIsNone(result["clause_status"])
