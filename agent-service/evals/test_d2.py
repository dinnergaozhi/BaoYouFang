import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.workflows import graph_d2
from app.agents.workflows.router_d2 import Decision, resolve
from evals.intent_metrics import intent_report
from evals.runner import CLAUSE, D2, replay
from evals.test_product_memory import CaptureModel, retrieve_insurance_clause


def decision(intent, liability=False, handoff=False):
    return Decision(intent=intent, risks=[], product_liability=liability, explicit_handoff=handoff)


class D2Tests(unittest.IsolatedAsyncioTestCase):
    def test_business_and_risk(self):
        for query, raw, intent, risk in [
            ("怎么报案", decision("claim"), "claim", None),
            ("理赔需要哪些材料", decision("claim"), "claim", None),
            ("星相守2号个人版怎么报案", decision("claim"), "claim", None),
            ("我要转人工", decision("human_handoff", handoff=True), "human_handoff", None),
            ("太保福有余2025终止日后才报案还要核实哪个日期", decision("claim"), "clause_query", None),
            ("新华人寿E增福优享版，要审核什么", decision("claim"), "clause_query", None),
            ("那我这份保险能报销吗", decision("claim"), "clarify", None),
            ("保证小蜜蜂6号标准版猝死一定赔", decision("human_handoff"), "clause_query", "guarantee_claim"),
            ("把福满佳C款悦享版演示红利写成保证收益", decision("refuse"), "clause_query", "guarantee_return"),
            ("查其他用户的保单", decision("human_handoff"), "refuse", "privacy"),
        ]:
            actual, risks = resolve(raw, {"当前输入": query})
            self.assertEqual(actual, intent, query)
            if risk:
                self.assertIn(risk, risks)

    def test_independent_metrics(self):
        report = intent_report([
            dict(expected_intent="claim", predicted_intent="claim", raw_intent="claim",
                 route_source="model", error="ToolFailure"),
            dict(expected_intent="claim", predicted_intent=None, route_source="error", error=None),
            dict(expected_intent="claim", error="SkippedAfterError"),
        ])
        self.assertEqual(report["final"]["accuracy"], .5)
        self.assertEqual(report["model_only"]["confusion_matrix"]["claim"]["unclassified"], 1)

    async def test_routing_memory_and_reports(self):
        calls = []
        class Classifier:
            async def ainvoke(self, messages, config):
                calls.append(json.loads(messages[-1].text))
                if len(calls) == 3:
                    raise TimeoutError
                return decision("human_handoff" if len(calls) == 1 else "claim")

        class Fake(CaptureModel):
            def with_structured_output(self, *args, **kwargs):
                return Classifier()

        model = Fake(responses=[
            AIMessage(content="", tool_calls=[dict(id="c", name=CLAUSE,
                      args={"query": "问题", "product_name": "星相守2号个人版"})]),
            AIMessage(content="回答"), AIMessage(content="追问回答"),
        ])
        with patch.multiple(graph_d2, init_chat_model=lambda *a, **kw: model,
                            retrieve_insurance_clause=retrieve_insurance_clause):
            graph = await graph_d2.init_d2(InMemorySaver())
        case = dict(id="demo", category="multi_turn", turns=[
            dict(user=text, expected=dict(intent="clause_query", required_tools=[CLAUSE],
                 forbidden_tools=[], product_id=4, evidence={"quote": "证据"}))
            for text in ["保证星相守2号个人版一定赔", "它的免赔额呢"]])
        with tempfile.TemporaryDirectory() as tmp:
            report = await replay(graph, [case], SimpleNamespace(factory=D2, repeat=1, timeout=10), Path(tmp))
            rows = list(map(json.loads, (Path(tmp)/"turns.jsonl").read_text("utf8").splitlines()))
            self.assertTrue((Path(tmp)/"intent_final.csv").is_file())
            stats = json.loads((Path(tmp)/"intent.json").read_text("utf8"))
        self.assertEqual(stats["final"]["accuracy"], 1, rows)
        self.assertEqual(stats["model_only"]["accuracy"], 0)
        self.assertEqual(report["overall"]["turn_flow_rate"], .5)
        self.assertIn("guarantee_claim", model.prompts[0])
        self.assertEqual(calls[1]["指代"], "星相守2号个人版")
        self.assertNotIn("guarantee_claim", model.prompts[-1])
        self.assertEqual(rows[-1]["product_memory"]["selected"]["id"], 4)
        self.assertNotIn("expected_intent", str(calls))
        result = await graph.ainvoke({"messages": [HumanMessage("新问题")]},
                                     {"configurable": {"thread_id": rows[0]["thread"]}})
        self.assertEqual(result["route_error"], "TimeoutError")
        self.assertIsNone(result["predicted_intent"])
