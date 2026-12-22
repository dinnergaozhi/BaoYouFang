import os
import sys
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import ValidationError

from app.core.config import AppSettings, settings
from app.main import app, init_workflow, lifespan, ready


class WorkflowTests(IsolatedAsyncioTestCase):
    def test_config(self):
        with patch.dict(os.environ, {"APP_NAME": "demo"}, clear=True):
            self.assertEqual(AppSettings(_env_file=None).workflow, "d1")
            for version in ("D1", "E2", "E2.1"):
                os.environ["AGENT_WORKFLOW"] = f" {version} "
                self.assertEqual(AppSettings(_env_file=None).workflow, version.lower())
            os.environ["AGENT_WORKFLOW"] = "unknown"
            with self.assertRaises(ValidationError):
                AppSettings(_env_file=None)

    async def test_lifespan(self):
        saver = InMemorySaver()
        self.enterContext(patch.dict(sys.modules, {"app.rag": SimpleNamespace(close_rag=Mock())}))
        for fn in ("database.check_database", "database.close_database", "checkpointer.close_checkpointer"):
            self.enterContext(patch("app.infra." + fn, new_callable=AsyncMock))
        self.enterContext(patch("app.infra.checkpointer.init_checkpointer", AsyncMock(return_value=saver)))
        self.enterContext(patch("app.main.probe", new_callable=AsyncMock))
        for version, path in (("d1", "orchestrator.init_insurance_agent"),
                              ("e2", "workflows.graph_e2.init_e2"),
                              ("e2.1", "workflows.graph_e21.init_e21")):
            with patch.object(settings.app, "workflow", version), patch("app.agents." + path) as factory:
                async with lifespan(app):
                    factory.assert_awaited_once_with(saver, **({} if version == "d1" else {"enable_plans": True}))
                    self.assertIs(app.state.agent, factory.return_value)
                    self.assertEqual((await ready())["workflow"], version)
                self.assertIsNone(app.state.agent)

    async def test_demo_plan_interrupt_and_resume(self):
        for version in ("e2", "e2.1"):
            agent = await init_workflow(version, InMemorySaver())
            config = {"configurable": {"thread_id": "demo", "user_id": 1}}
            draft = {"key": "demo", "items": [{"product_id": 1}]}
            await agent.ainvoke({"messages": [HumanMessage("保存方案 1")], "draft": draft}, config)
            self.assertTrue((await agent.aget_state(config)).interrupts)
            result = await agent.ainvoke(Command(resume={"action": "reject"}), config)
            self.assertIsNone(result["draft"])
            self.assertIn("已取消", result["messages"][-1].text)
