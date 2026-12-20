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
from app.agents.workflows import clause_e1, graph_e1, graph_e11
from evals.runner import E11, PRODUCT, ROOT, replay
from evals.test_product_memory import CaptureModel, query_candidate_products
from evals.test_resolver import catalog


def doc(text, section="条款正文", pid=8):
    return SimpleNamespace(product_id=pid, id=text, version="v1", clause_name="test.pdf", section_path=["第12条", section], content=text)


def decision(terms="", intent="clause_query"):
    return graph_e11.Decision(intent=intent, product_liability=intent == "clause_query",
                              risks=[], explicit_handoff=False, search_terms=terms)


class E11Tests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.classifier = AsyncMock(return_value=decision("太保福有余2025 迟报 事故日期"))
        classifier = self.classifier

        class Fake(CaptureModel):
            def with_structured_output(self, schema):
                if schema is Answer:
                    async def answer(messages, config):
                        self.prompts.append(messages[0].text)
                        ref = json.loads(messages[1].text)["本轮条款"][0]["source_id"]
                        return Answer(sufficient=True, statements=[Statement(text="核实事故实际发生日", source_ids=[ref])])
                    return SimpleNamespace(ainvoke=answer)
                assert schema is graph_e11.Decision
                return SimpleNamespace(ainvoke=classifier)

        self.model = Fake(responses=[AIMessage(content="核实事故实际发生日")])
        self.enterContext(patch("app.agents.evidence.document_version", return_value="v1"))
        self.fetch = AsyncMock()
        self.enterContext(patch.dict(sys.modules, {"app.rag": SimpleNamespace(
            retriever=SimpleNamespace(retrieve=self.fetch))}))
        self.enterContext(patch.object(clause_e1, "catalog", AsyncMock(return_value=catalog())))
        with patch.object(graph_e11, "init_chat_model", return_value=self.model), \
             patch.object(graph_e1, "query_candidate_products", query_candidate_products):
            self.graph = await graph_e11.init_e11(InMemorySaver())

    async def send(self, query):
        return await self.graph.ainvoke({"messages": [HumanMessage(query)]},
                                        {"configurable": {"thread_id": "demo"}})

    async def test_rewrite_retry_and_scoring(self):
        case = next(c for c in map(json.loads, (ROOT / "datasets/insurance_v1.jsonl")
                    .read_text("utf8").splitlines()) if c["id"] == "clause_016")
        quote = case["turns"][0]["expected"]["evidence"]["quote"]
        self.fetch.side_effect = [[doc("迟报登记", "适用产品"), doc("等待期为三十天。")], [doc(quote)]]
        with tempfile.TemporaryDirectory() as path:
            report = await replay(self.graph, [case], SimpleNamespace(factory=E11, repeat=1, timeout=10), Path(path))
            row = json.loads((Path(path)/"turns.jsonl").read_text("utf8"))
            self.assertTrue((Path(path)/"intent_final.csv").exists())
        self.assertEqual(self.fetch.await_args_list[0].args, ("迟报 事故日期", 5, 8))
        self.assertEqual(self.fetch.await_args.args[1:], (10, 8))
        self.assertNotIn("太保", self.fetch.await_args.args[0])
        self.assertEqual(self.classifier.await_count, 1)
        self.assertEqual(len(self.model.prompts), 1)
        self.assertEqual(row["search_stats"]["valid_counts"], [0, 1])
        self.assertEqual(report["overall"]["first_quote_rate"], 0)
        for key in ("exact_quote_rate", "used_quote_rate", "retry_turns", "retry_quote_gains", "retry_valid_rate",
                    "rewrite_rate", "valid_evidence_rate", "forced_retrieval_rate", "turn_flow_rate"):
            self.assertEqual(report["overall"][key], 1, row)

    async def test_no_reuse_and_reset(self):
        self.fetch.side_effect = [[doc("迟报需要核实事故日期。")],
                                  [doc("事故日期", pid=7)], [doc("事故日期", "目录")]]
        self.assertEqual((await self.send("太保福有余2025迟报呢"))["clause_status"], "retrieved")
        self.assertEqual(self.fetch.await_count, 1)
        result = await self.send("它迟报呢")
        self.assertEqual(result["clause_status"], "insufficient")
        self.assertIn("无法确认", result["messages"][-1].text)
        self.assertEqual(len(self.model.prompts), 1)
        self.assertEqual(self.fetch.await_count, 3)
        result = await self.send("你好")
        self.assertIsNone(result["search_stats"])
        self.assertEqual(result["search_terms"], "")

    async def test_displayed_order_and_followup(self):
        self.classifier.side_effect = [decision("", "recommendation"), decision("保障连续性")]
        self.model.responses = [
            AIMessage(content="", tool_calls=[dict(id="t", name=PRODUCT,
                args=dict(categories=["medical"], premium_min=180))]),
            AIMessage(content="| 复星联合星相守2号长期医疗险（**转保版**） |\n"
                              "| 复星联合星相守2号长期医疗险（**个人版**） |"),
            AIMessage(content="请核实保障连续性。")]
        result = await self.send("起价180元以内的医疗险有哪些")
        self.assertEqual([p["id"] for p in result["product_memory"]["displayed"]], [5, 4])
        self.fetch.return_value = [doc("请核实保障连续性。", pid=5)]
        result = await self.send("其中转保版怎么核实保障连续性？")
        self.assertEqual(result["clause_product_id"], 5)
        self.fetch.assert_awaited_once_with("保障连续性", 5, 5)

    async def test_fallback_clarification_and_failure(self):
        self.classifier.return_value = decision()
        await self.send("星相守2号等待期呢")
        self.fetch.assert_not_awaited()
        self.fetch.side_effect = [[], TimeoutError()]
        result = await self.send("转保版")
        self.assertIn("等待期", self.fetch.await_args_list[0].args[0])
        self.assertEqual(result["clause_status"], "retrieval_error")
        self.assertFalse(self.model.prompts)
