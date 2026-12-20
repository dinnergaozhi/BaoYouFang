import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers.openai_tools import JsonOutputKeyToolsParser
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.evidence import Answer, Statement
from app.agents.memory.products import ProductMemory
from app.agents.workflows import clause_e1, graph_e12, graph_e121, router_e121
from evals import benchmark_v2, runner
from evals.test_e11 import doc
from evals.test_product_memory import CaptureModel
from evals.test_resolver import catalog


def fields(**extra):
    return dict(dict(intent="clause_query", risks=[], product_liability=True, explicit_handoff=False,
                     product_relation="continue_current", search_terms="付款条款"), **extra)


def response(args):
    return AIMessage(content="", tool_calls=[dict(name="Decision", id="r", args=args)],
                     usage_metadata=dict(input_tokens=9, output_tokens=2, total_tokens=11))


class RouterTests(unittest.IsolatedAsyncioTestCase):
    async def call(self, outputs, query="这款付款有什么要求？"):
        invoke = AsyncMock(side_effect=outputs)
        route = router_e121.make_router(SimpleNamespace(
            with_structured_output=lambda schema: SimpleNamespace(ainvoke=invoke)))
        result = await route({"messages": [HumanMessage(query)]})
        self.assertEqual(invoke.await_count, len(outputs))
        return result

    async def test_local_fallback_does_not_bypass_risk(self):
        result = await self.call([fields(product_relation="private text", search_terms=None)])
        self.assertEqual(result["product_relation"], "unclear")
        self.assertEqual(result["search_terms"], "")
        self.assertEqual(result["route_trace"]["recovery"], "local")
        self.assertNotIn("private text", str(result["route_trace"]))
        self.assertIsNone(result["route_error"])
        result = await self.call([fields(product_relation=None, risks=["privacy"])])
        self.assertEqual(result["active_workflow"], "refuse")

    async def test_strict_core_and_retry_limit(self):
        for invalid in (None, fields(intent="unknown"), fields(risks=["bad"]),
                        fields(product_liability="yes"), fields(explicit_handoff=1)):
            result = await self.call([invalid, fields()])
            self.assertEqual(result["route_trace"]["recovery"], "retry")
            self.assertIsNone(result["route_error"])
        result = await self.call([fields(risks=None), fields(risks=None)])
        self.assertEqual(result["active_workflow"], "router_error")
        self.assertEqual(result["route_error"], "ValidationError")
        self.assertEqual(len(result["route_trace"]["errors"]), 2)
        self.assertIsNone(result["route_trace"]["recovery"])
        result = await self.call([TimeoutError()])
        self.assertEqual(result["route_error"], "TimeoutError")
        result = await self.call([], "你好")
        self.assertEqual(result["route_trace"]["attempts"], 0)

    def test_topic_switch_and_product_guards(self):
        products = catalog()
        cases = {c["id"]: c for c in benchmark_v2.load("e2")}
        state = {"product_relation": "continue_current"}
        for pid in (4, 8, 12):
            memory = ProductMemory(selected={"id": pid, "name": products[pid-1].name})
            query = cases[f"v2_e2_topic_{pid:03}"]["turns"][1]["user"]
            self.assertIsNone(graph_e12.choose_product(query, products, memory, state)[0].product_id)
            for text in (query, "换个问题，等待期多久？", "改成问免责条款"):
                match, _ = graph_e121.choose_product(text, products, memory, state)
                self.assertEqual(match.product_id, pid)
        for text in ("换个产品，付款呢？", "换到未知保障险", "换一款医疗险", "改成其他产品",
                     "换到付款条款，顺便问另一款", "换到星相守2号新版"):
            match, _ = graph_e121.choose_product(text, products, memory, state)
            self.assertIsNone(match.product_id, text)
        match, _ = graph_e121.choose_product("换到星相守2号转保版", products, memory, state)
        self.assertEqual(match.product_id, 5)

    async def test_replay_retry_cost_and_fresh_citations(self):
        class Fake(CaptureModel):
            def with_structured_output(self, schema):
                if schema is Answer:
                    async def answer(messages, config):
                        ref = json.loads(messages[1].text)["本轮条款"][0]["source_id"]
                        return Answer(sufficient=True, statements=[Statement(text="核对金额", source_ids=[ref])])
                    return SimpleNamespace(ainvoke=answer)
                return self | JsonOutputKeyToolsParser(key_name=schema["title"], first_tool_only=True)

        case = next(c for c in benchmark_v2.load("e2") if c["id"] == "v2_e2_topic_008")
        model = Fake(responses=[response(fields(intent="bad")), response(fields(product_relation="explicit")),
                                response(fields(product_relation="unknown"))])
        evs = [t["expected"]["evidence"] for t in case["turns"]]
        products = catalog()
        products[7].clause_name = evs[0]["pdf"]
        docs = []
        for ev in evs:
            passage = doc("付款条款 " + ev["quote"])
            passage.version, passage.clause_name = ev["version"], ev["pdf"]
            docs.append([passage])
        fetch = AsyncMock(side_effect=docs)
        self.enterContext(patch.dict(sys.modules, {"app.rag": SimpleNamespace(
            retriever=SimpleNamespace(retrieve=fetch))}))
        self.enterContext(patch("app.agents.evidence.document_version", return_value=evs[0]["version"]))
        self.enterContext(patch.object(clause_e1, "catalog", AsyncMock(return_value=products)))
        opts = SimpleNamespace(dataset="insurance_v2", factory=runner.E121, repeat=1, timeout=10)
        with tempfile.TemporaryDirectory() as tmp, patch.object(graph_e121, "init_chat_model", return_value=model):
            graph = await graph_e121.init_e121(InMemorySaver())
            report = await runner.replay(graph, [case], opts, Path(tmp))
            a, b = map(json.loads, (Path(tmp)/"turns.jsonl").read_text("utf8").splitlines())
        self.assertEqual(a["router_tokens"], 22)
        self.assertEqual(a["route_retry_tokens"], 11)
        self.assertEqual(b["router_tokens"], 11)
        self.assertEqual(b["resolution_source"], "current")
        self.assertEqual(b["answer_status"], "cited")
        self.assertTrue(b["fresh_evidence_ok"])
        self.assertFalse(b["evidence_reused"])
        self.assertEqual(fetch.await_count, 2)
        metrics = report["overall"]
        self.assertEqual(metrics["route_errors"], 0)
        self.assertEqual(metrics["routing"]["initial_error_turns"], 2)
        self.assertEqual(metrics["routing"]["local_recoveries"], 1)
        self.assertEqual(metrics["routing"]["retry_successes"], 1)
        self.assertEqual(metrics["routing"]["recovered_turns"], 2)
