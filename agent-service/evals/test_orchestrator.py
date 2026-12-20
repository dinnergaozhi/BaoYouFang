import json
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.orchestrator import init_insurance_agent, router, recent_dialogue
from app.agents.schemas import RouteResult
from app.modules.chat.schema import ChatRequest
from app.modules.chat.service import ChatService
from evals.runner import invoke, score, summarize
from evals.test_runner import Model


class TestOrchestrator(unittest.IsolatedAsyncioTestCase):
    async def test_router_error_is_not_a_successful_fallback(self):
        graph = await init_insurance_agent(InMemorySaver())
        row = dict(user="怎么操作", thread="failure", tools=[], answer="", error=None,
                   usage=[], first_text_ms=None)
        with patch.object(router, "route", side_effect=TimeoutError):
            await invoke(graph, row, 10)
        score(row, {"required_tools": [], "forbidden_tools": []})
        self.assertIn("稍后", row["answer"])
        self.assertFalse(row["flow_ok"])
        stats = summarize([dict(row, turn=1)])
        self.assertEqual(stats["route_errors"], 1)
        self.assertEqual(stats["fallback_turns"], 0)

    async def test_confirmation_and_switch(self):
        fake = Model(responses=[AIMessage(content="要查第二款吗？"), AIMessage(content="继续查询")])
        with patch("app.agents.insurance_advisor.init_chat_model", return_value=fake):
            graph = await init_insurance_agent(InMemorySaver())
        config = {"configurable": {"thread_id": "confirm"}}
        decisions = [RouteResult(intent=i, reason="test") for i in ("recommendation_plan", "claim")]
        with patch.object(router, "route", side_effect=decisions) as route:
            for question in ("帮我比较医疗险", "谢谢", "好！"):
                result = await graph.ainvoke({"messages": [HumanMessage(question)]}, config)
            self.assertEqual(result["route_source"], "confirmation")
            self.assertEqual(result["messages"][-1].text, "继续查询")
            result = await graph.ainvoke({"messages": [HumanMessage("好的，改查理赔进度")]}, config)
            self.assertEqual(route.await_count, 2)
            context = json.loads(route.await_args.args[1])
            self.assertEqual(context["dialogue"][0]["text"], "帮我比较医疗险")
            self.assertEqual(result["active_workflow"], "claim")
            self.assertIn("报案号", result["messages"][-1].text)
            end = await graph.ainvoke({"messages": [HumanMessage("再见")]}, config)
            self.assertIsNone(end["business_context"])

    async def test_error_vs_fallback_and_recovery(self):
        graph = await init_insurance_agent(InMemorySaver())
        config = {"configurable": {"thread_id": "error"}}
        decisions = [TimeoutError("private"), None, RouteResult(intent="fallback", reason="unclear")]
        model = AsyncMock(side_effect=decisions)
        with patch.object(router, "model_with_structured_output", AsyncMock(ainvoke=model)):
            for error in ("TimeoutError", "ValidationError", None):
                result = await graph.ainvoke({"messages": [HumanMessage("？")]}, config)
                self.assertEqual(result["route_error"], error)
                self.assertEqual(result["route_source"], "error" if error else "model")
                self.assertEqual(result["active_workflow"], None if error else "fallback")
                self.assertIn("稍后" if error else "补充", result["messages"][-1].text)
            self.assertIn("nostream", model.await_args.kwargs["config"]["tags"])

    async def test_chat_service_delivers_fixed_replies(self):
        service = ChatService(await init_insurance_agent(InMemorySaver()), AsyncMock())
        service.db.begin = lambda: AsyncMock()
        self.enterContext(patch("app.modules.chat.service.ChatThreadRepository.required_owner", return_value=True))
        for intent, query, expected in [
            ("claim", "意外理赔需要哪些材料", "事故经过"),
            ("human_handoff", "转人工", "尚未创建工单"),
            ("fallback", "不明", "补充"),
        ]:
            with patch.object(router, "route", return_value=RouteResult(intent=intent, reason="test")):
                events = [e async for e in (await service.prepare(ChatRequest(thread_id=uuid4(), message=query), 1))]
                self.assertEqual([e.event for e in events], ["message", "done"])
                self.assertIn(expected, events[0].data)

    async def test_async_chat_limit_and_reset(self):
        model = AsyncMock()
        model.ainvoke.side_effect = [AIMessage(content=str(i)) for i in range(4)]
        with patch("app.agents.chitchat.init_chat_model", return_value=model):
            graph = await init_insurance_agent(InMemorySaver())
        config = {"configurable": {"thread_id": "chat"}}
        intents = ["chitchat"] * 4 + ["claim", "chitchat"]
        with patch.object(router, "route", side_effect=[RouteResult(intent=i, reason="test") for i in intents]):
            counts = []
            for i in range(6):
                result = await graph.ainvoke({"messages": [HumanMessage(str(i))]}, config)
                counts.append(result["chitchat_count"])
        self.assertEqual(counts, [1, 2, 3, 3, 0, 1])
        self.assertEqual(model.ainvoke.await_count, 4)

    def test_context_excludes_tool_data(self):
        messages = [HumanMessage(str(i)) for i in range(8)] + [
            AIMessage(content="internal", tool_calls=[dict(name="tool", args={}, id="a")]),
            ToolMessage(content="secret", tool_call_id="a"), AIMessage(content="x"*1000)]
        history = recent_dialogue(messages)
        self.assertEqual(len(history), 6)
        self.assertEqual(len(history[-1]["text"]), 600)
        self.assertNotIn("secret", str(history))
        self.assertNotIn("internal", str(history))

    async def test_advisor_inherits_parent_history(self):
        fake = Model(responses=[AIMessage(content="first"), AIMessage(content="second")])
        with patch("app.agents.insurance_advisor.init_chat_model", return_value=fake):
            graph = await init_insurance_agent(InMemorySaver())
        config = {"configurable": {"thread_id": "startup-test"}}
        route = RouteResult(intent="recommendation_plan", reason="test")
        with patch.object(router, "route", return_value=route):
            for question in ("one", "two"):
                result = await graph.ainvoke({"messages": [HumanMessage(question)]}, config)
        self.assertEqual([m.content for m in result["messages"]], ["one", "first", "two", "second"])
