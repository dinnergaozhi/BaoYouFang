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
from app.agents.memory.products import ProductMemory
from app.agents.workflows import clause_e1, graph_e12
from evals import benchmark_v2, runner
from evals.test_e11 import doc
from evals.test_product_memory import CaptureModel
from evals.test_resolver import catalog


class E12Tests(unittest.IsolatedAsyncioTestCase):
    def test_product_precedence_and_guards(self):
        products = catalog()
        a, b = [dict(id=p.id, name=p.name) for p in products[3:5]]
        memory = ProductMemory(selected=b)
        state = dict(product_history=[a, b], product_relation="continue_current")

        def resolve(text):
            return graph_e12.choose_product(text, products, memory, state)[0].product_id

        self.assertEqual(resolve("那发票要和什么核对？"), 5)
        self.assertEqual(resolve("同一款的进口镜架补贴呢？"), 5)
        self.assertEqual(resolve("回到最开始那款，等待期呢"), 4)
        self.assertEqual(resolve("换到太保福有余2025"), 8)
        for text in ("改成其他产品", "星相守2号新版", "达尔文", "第三款", "换到未知99号"):
            self.assertIsNone(resolve(text), text)
        state["product_relation"] = "switch_product"
        self.assertIsNone(resolve("另一份合同呢"))
        state["product_relation"] = "continue_current"
        memory.needs_confirmation = True
        self.assertIsNone(resolve("要核对什么？"))
        memory.needs_confirmation = False
        memory.selected = dict(id=4, name=b["name"])
        self.assertIsNone(resolve("期限呢？"))

    async def asyncSetUp(self):
        self.classify = AsyncMock()
        classify = self.classify

        class Fake(CaptureModel):
            def with_structured_output(self, schema):
                if schema is graph_e12.Decision:
                    return SimpleNamespace(ainvoke=classify)
                assert schema is Answer

                async def answer(messages, config):
                    self.prompts.append(messages[1].text)
                    ref = json.loads(messages[1].text)["本轮条款"][0]["source_id"]
                    return Answer(sufficient=True, statements=[Statement(text="核对清单", source_ids=[ref])])
                return SimpleNamespace(ainvoke=answer)

        self.model = Fake(responses=[AIMessage(content="ok")])
        self.fetch = AsyncMock()
        self.enterContext(patch.dict(sys.modules, {"app.rag": SimpleNamespace(
            retriever=SimpleNamespace(retrieve=self.fetch))}))
        self.enterContext(patch("app.agents.evidence.document_version", return_value="v1"))
        self.enterContext(patch.object(clause_e1, "catalog", AsyncMock(return_value=catalog())))
        with patch.object(graph_e12, "init_chat_model", return_value=self.model):
            self.graph = await graph_e12.init_e12(InMemorySaver())

    def decisions(self, *relations):
        self.classify.side_effect = [graph_e12.Decision(
            intent="clause_query", risks=[], product_liability=True, explicit_handoff=False,
            search_terms="清单", product_relation=relation) for relation in relations]

    async def test_fresh_search_and_citation(self):
        case = next(c for c in benchmark_v2.load("e2") if c["id"] == "v2_e2_detail_001")
        ev = case["turns"][0]["expected"]["evidence"]
        products = catalog()
        products[0].clause_name = ev["pdf"]
        self.decisions("explicit", "continue_current")
        passage = doc(ev["quote"].replace("清单", "清单\n"), pid=1)
        passage.clause_name, passage.version = ev["pdf"], ev["version"]
        self.fetch.return_value = [passage]
        opts = SimpleNamespace(dataset="insurance_v2", factory=runner.E12, repeat=1, timeout=10)
        with tempfile.TemporaryDirectory() as tmp, patch.object(clause_e1, "catalog", AsyncMock(return_value=products)), \
             patch("app.agents.evidence.document_version", return_value=ev["version"]):
            report = await runner.replay(self.graph, [case], opts, Path(tmp))
            rows = list(map(json.loads, (Path(tmp)/"turns.jsonl").read_text("utf8").splitlines()))
        self.assertEqual(self.classify.await_count, 2)
        self.assertEqual(len(self.model.prompts), 2)
        self.assertEqual(rows[1]["resolution_source"], "current")
        self.assertTrue(rows[1]["history_available"])
        self.assertFalse(rows[1]["evidence_reused"])
        self.assertEqual(report["overall"]["history"]["effective_flow_rate"], 1)
        self.assertNotEqual(rows[0]["citations"][0]["source_id"], rows[1]["citations"][0]["source_id"])
        for row in rows:
            self.assertTrue(row["first_quote_hit"] and row["used_quote_hit"])
            self.assertEqual([t["source"] for t in row["tools"]], ["e1_forced"])

    async def test_previous_and_thread_isolation(self):
        self.decisions("explicit", "switch_product", "refer_previous", "continue_current")
        self.fetch.side_effect = [[doc("核对清单", pid=pid)] for pid in (8, 9, 8)]

        async def send(text, thread="demo"):
            return await self.graph.ainvoke({"messages": [HumanMessage(text)]},
                                           {"configurable": {"thread_id": thread}})

        await send("太保福有余2025清单")
        await send("换到新华人寿E增福优享版的清单")
        result = await send("回到之前那款，清单呢")
        self.assertEqual(result["resolution_source"], "previous")
        self.assertEqual(result["clause_product_id"], 8)
        other = await send("清单呢", "another")
        self.assertEqual(other["clause_status"], "not_found")
        self.assertEqual(self.fetch.await_count, 3)
