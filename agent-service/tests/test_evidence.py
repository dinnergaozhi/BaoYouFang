import json
import sys
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.evidence import Answer, Statement, collect, validated_answer
from app.agents.orchestrator import init_insurance_agent, router
from app.agents.workflows import clause_e1
from app.agents.workflows.clause_e11 import usable_chunks
from app.modules.chat.service import ChatService


def doc(key, title, body, pid=7, version="v1", name="test.pdf"):
    return SimpleNamespace(id=key, product_id=pid, version=version, clause_name=name,
                           section_path=[title], content=body)


class EvidenceTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fetch = AsyncMock()
        self.enterContext(patch.dict(sys.modules, {"app.rag": SimpleNamespace(
            retriever=SimpleNamespace(retrieve=self.fetch))}))
        self.enterContext(patch("app.agents.evidence.document_version", return_value="v1"))

    async def test_scope(self):
        self.fetch.return_value = [None, doc("1", "a", "b", pid=8), doc("2", "a", "b", version="v0"),
                                   doc("3", "a", "b", name="other.pdf"), doc("4", "a", "b")]
        async def fetch():
            return (await collect("等待期", 5, 7, "test.pdf"))["chunks"]
        first, second = await fetch(), await fetch()
        self.assertEqual([c["chunk_id"] for c in second], ["4"])
        answer = Answer(sufficient=True, statements=[Statement(text="测试", source_ids=[first[0]["source_id"]])])
        self.assertIsNone(validated_answer(answer, second, False))
        self.assertIsNone(validated_answer(answer, first, True))
        answer.sufficient = False
        self.assertIsNone(validated_answer(answer, first, False))

    def test_irrelevant_payout_and_fabricated_page(self):
        evidence = [dict(source_id="E1", section_path=["保险责任"], content="住院医疗费用。")]
        self.assertFalse(usable_chunks(evidence, "骨折能赔吗", payout=True))
        answer = Answer(sufficient=True, statements=[Statement(text="详见第32页", source_ids=["E1"])])
        self.assertIsNone(validated_answer(answer, evidence, False))

    async def test_payout_stream(self):
        self.fetch.side_effect = [[], [doc("1", "保险责任", "住院费用可按约定给付。")],
                                  [doc("2", "责任免除", "故意行为不承担责任。")],
                                  [doc("3", "释义", "住院是指办理入院手续。")]]
        product = SimpleNamespace(name="测试险", id=7, clause_name="test.pdf")
        self.enterContext(patch.object(clause_e1, "catalog", return_value=[product]))
        self.enterContext(patch.object(router, "route", return_value=SimpleNamespace(intent="claim")))

        async def answer(messages, config):
            self.assertIn("nostream", config["tags"])
            chunks = json.loads(messages[-1].text)["本轮条款"]
            return Answer(sufficient=True, statements=[
                Statement(text=c["content"], source_ids=[c["source_id"]]) for c in chunks])

        model = Mock()
        model.with_structured_output.return_value.ainvoke = answer
        with patch("app.agents.insurance_advisor.advisor_model", return_value=model):
            with patch("app.agents.orchestrator.init_insurance_advisor", return_value=clause_e1.clarify_product):
                graph = await init_insurance_agent(InMemorySaver())
        config = {"configurable": {"thread_id": "test"}}
        data = {"messages": [HumanMessage("测试险住院能赔吗")]}
        events = [item async for item in ChatService(graph, None).stream(data, config)]
        self.assertEqual([item.event for item in events], ["message", "additional_info", "done"])
        self.assertEqual(self.fetch.await_count, 4)
        sources = events[1].data["clause_sources"]
        self.assertEqual(len(sources), 3)
        for source in sources:
            self.assertIn("[" + source["source_id"] + "]", events[0].data)
        saved = (await graph.aget_state(config)).values["messages"][-1]
        self.assertEqual(saved.additional_kwargs["additional_info"], events[1].data)
        self.fetch.side_effect = None
        self.fetch.return_value = [doc("1", "保险责任", "住院按约定给付。")]
        result = await graph.ainvoke({"messages": [HumanMessage("测试险住院能赔吗")]}, config)
        self.assertIn("责任免除", result["messages"][-1].text)
        self.assertFalse(result["messages"][-1].additional_kwargs)
