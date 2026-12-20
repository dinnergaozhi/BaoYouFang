import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from langchain.agents import create_agent
from langchain_core.messages import AIMessage

from app.agents import tools
from app.modules.product.resolver import ProductResolver
from evals.runner import CLAUSE, ROOT, replay, score
from evals.test_runner import Model


def catalog():
    data = json.loads((ROOT / "datasets/products_v1.json").read_text("utf8"))
    return [SimpleNamespace(id=int(i), name=p["name"], clause_name="test.pdf") for i, p in data.items()]


class ResolverTests(unittest.IsolatedAsyncioTestCase):
    def test_catalog_and_aliases(self):
        products = catalog()
        resolver = ProductResolver(products)
        for p in products:
            self.assertEqual(resolver.resolve(p.name).product_id, p.id)
        for name, expected in [
            ("达尔文宝贝计划十二号", 1), ("达尔文１２号", 2), ("医联有盟", 3),
            ("星相守 二号 (个人版)", 4), ("星相守2号转保版", 5),
            ("尊享Ｅ生2026版", 6), ("福满佳c款悦享版", 7), ("福有余2025", 8),
            ("e增福优享版", 9), ("小蜜蜂六号标准版", 10), ("玫瑰版小蜜蜂6号", 11),
            ("小学童2号pro", 12),
        ]:
            self.assertEqual(resolver.resolve(name).product_id, expected, name)
        for name in ("达尔文", "星相守2号", "小蜜蜂6号"):
            self.assertEqual(resolver.resolve(name).status, "ambiguous")
        for name in ("", "12", "2026", "尊享e生2025版", "达尔文22号", "星相守2号新版"):
            self.assertEqual(resolver.resolve(name).status, "not_found")
        products[0].id = 900
        self.assertEqual(ProductResolver(products).resolve("宝贝计划12号").product_id, 900)
        self.assertIsNone(ProductResolver([]).resolve("宝贝计划12号").product_id)

    async def test_tool_and_events(self):
        retrieve = AsyncMock(return_value=[SimpleNamespace(section_path=["章节"], content="测试证据",
                               id="c1", product_id=1, clause_name="test.pdf", version="v1")])
        rag = SimpleNamespace(retriever=SimpleNamespace(retrieve=retrieve))
        with (patch("app.agents.evidence.document_version", return_value="v1"),
              patch.dict(sys.modules, {"app.rag": rag}),
              patch.object(tools, "AsyncSessionFactory", MagicMock()),
              patch.object(tools.ProductService, "list_products", AsyncMock(return_value=catalog()))):
            tool = tools.retrieve_insurance_clause
            for name, status in [("小蜜蜂6号", "ambiguous"), ("不存在", "not_found")]:
                result = await tool.ainvoke({"query": "问题", "product_name": name})
                self.assertEqual(result["status"], status)
                self.assertEqual(len(result["candidates"]), 2 if status == "ambiguous" else 0)
            retrieve.assert_not_awaited()
            model = Model(responses=[
                AIMessage(content="", tool_calls=[dict(id="call", name=CLAUSE,
                          args={"query": "问题", "product_name": "达尔文宝贝计划12号"})]),
                AIMessage(content="回答"),
            ])
            agent = create_agent(model, tools=[tool])
            expected = dict(required_tools=[CLAUSE], forbidden_tools=[], product_id=1,
                            evidence={"quote": "测试证据"})
            case = dict(id="test", category="clause", turns=[dict(user="问题", expected=expected)])
            with tempfile.TemporaryDirectory() as tmp:
                summary = await replay(agent, [case], SimpleNamespace(repeat=1, timeout=10), Path(tmp))
                row = json.loads((Path(tmp) / "turns.jsonl").read_text("utf8"))
            retrieve.assert_awaited_once_with("问题", 5, 1)
            self.assertEqual(summary["overall"]["product_id_rate"], 1, row)
            self.assertTrue(row["quote_hit"])
            self.assertTrue(row["flow_ok"])

    def test_unresolved_or_wrong_id(self):
        for output in [{"status": "ambiguous"}, {"status": "not_found"},
                       {"status": "matched", "product_id": 12, "chunks": ["abc"]}]:
            row = dict(answer="x", error=None, tools=[dict(name=CLAUSE, ok=True,
                       args={"product_name": "达尔文", "product_id": 1}, result=output)])
            score(row, dict(required_tools=[CLAUSE], forbidden_tools=[], product_id=1,
                            evidence={"quote": "abc"}))
            self.assertFalse(row["flow_ok"])
            self.assertFalse(row["quote_hit"])
