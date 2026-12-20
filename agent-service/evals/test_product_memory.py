import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents import insurance_advisor_memory as experiment
from app.agents.memory.products import Observation, ProductMemory
from evals.runner import CLAUSE, PRODUCT, replay
from evals.test_runner import Model


CATALOG = [
    {"id": 4, "name": "复星联合星相守2号长期医疗险（个人版）"},
    {"id": 5, "name": "复星联合星相守2号长期医疗险（转保版）"},
]


def query_candidate_products(categories: list[str], premium_min: int):
    """Test catalog."""
    return CATALOG


def retrieve_insurance_clause(query: str, product_name: str):
    """Test evidence."""
    return {"status": "matched", "product_id": 4, "chunks": ["证据"]}


class CaptureModel(Model):
    prompts: list[str] = []

    def _generate(self, messages, *args, **kwargs):
        self.prompts.append(messages[0].text)
        return super()._generate(messages, *args, **kwargs)


class MemoryTests(unittest.IsolatedAsyncioTestCase):
    def test_filters_and_confirmation(self):
        memory = ProductMemory()
        for cap in [180, 200]:
            memory.update([Observation(PRODUCT, {"categories": ["medical"], "premium_min": cap},
                                       CATALOG)], "星相守2号转保版")
        self.assertEqual((memory.first_cap, memory.premium_cap), ("180", "200"))
        self.assertEqual(memory.reference("这款呢"), CATALOG[1]["name"])
        self.assertIsNone(memory.reference("换到达尔文12号，这款呢"))
        self.assertIsNone(memory.reference("第二款"))
        memory.update([Observation(CLAUSE, {}, {"status": "ambiguous",
                      "candidates": [p["name"] for p in CATALOG]})], "请确认")
        self.assertIsNone(memory.reference("它呢"))
        self.assertEqual(memory.reference("个人版"), CATALOG[0]["name"])
        memory.update([Observation(CLAUSE, {}, {"status": "not_found"})], "没有")
        self.assertFalse(memory.pending)
        self.assertIsNone(memory.reference("它呢"))
        memory.update([Observation(PRODUCT, {"categories": ["life"], "premium_min": 1}, [])], "无")
        self.assertEqual(memory.first_cap, "1")
        self.assertFalse(memory.displayed)

    async def test_checkpoint_and_runner(self):
        model = CaptureModel(responses=[
            AIMessage(content="", tool_calls=[dict(id="p", name=PRODUCT,
                      args={"categories": ["medical"], "premium_min": 180})]),
            AIMessage(content="星相守2号个人版也入选。\n1. 星相守2号转保版\n2. 星相守2号个人版"),
            AIMessage(content="", tool_calls=[dict(id="c", name=CLAUSE,
                      args={"query": "问题", "product_name": "星相守2号个人版"})]),
            AIMessage(content="回答"),
            AIMessage(content="新会话"),
            AIMessage(content="原会话"),
        ])
        with patch.multiple(experiment, init_chat_model=lambda **kw: model,
                            query_candidate_products=query_candidate_products,
                            retrieve_insurance_clause=retrieve_insurance_clause):
            agent = await experiment.init_insurance_advisor_with_memory(InMemorySaver())
        case = dict(id="test", category="multi_turn", turns=[
            dict(user="医疗险180以内", expected=dict(required_tools=[PRODUCT], forbidden_tools=[],
                 premium_min=180, categories=["medical"], expected_product_ids=[4, 5])),
            dict(user="第二款呢", expected=dict(required_tools=[CLAUSE], forbidden_tools=[],
                 product_id=4, evidence={"quote": "证据"})),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            report = await replay(agent, [case], SimpleNamespace(repeat=1, timeout=10), Path(tmp))
            rows = list(map(json.loads, (Path(tmp)/"turns.jsonl").read_text("utf8").splitlines()))
        self.assertEqual(report["overall"]["followup_product_id_rate"], 1, rows)
        self.assertEqual(rows[0]["product_memory"]["displayed"], CATALOG[::-1])
        self.assertIn('"reference_hint": "' + CATALOG[0]["name"] + '"', model.prompts[2])
        self.assertEqual(rows[1]["product_memory"]["selected"]["id"], 4)
        for thread in ["new", rows[0]["thread"]]:
            await agent.ainvoke({"messages": [HumanMessage("它呢")]}, {"configurable": {"thread_id": thread}})
        self.assertEqual(model.prompts[-2], experiment.SYSTEM_PROMPT)
        self.assertIn('"reference_hint": "星相守2号个人版"', model.prompts[-1])
