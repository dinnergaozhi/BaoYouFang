import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from evals.runner import ROOT, PRODUCT, CLAUSE, replay, score


class Model(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def query_candidate_products(categories: list[str], premium_min: int):
    """Return catalog fixture."""
    return [{"id": 4}]


class TestRunner(unittest.IsolatedAsyncioTestCase):
    async def test_live_graph(self):
        usage = dict(input_tokens=10, output_tokens=2, total_tokens=12)
        model = Model(responses=[
            AIMessage(content="", tool_calls=[dict(id="t1", name=PRODUCT,
                args=dict(categories=["medical"], premium_min=148))], usage_metadata=usage),
            AIMessage(content="product four", usage_metadata=usage)])
        memory = InMemorySaver()
        agent = create_agent(model, tools=[query_candidate_products], checkpointer=memory)
        cases = [json.loads(s) for s in (ROOT/"datasets/insurance_v1.jsonl").read_text("utf8").splitlines()]
        case = next(c for c in cases if c["id"] == "recommendation_001")
        with tempfile.TemporaryDirectory() as tmp:
            report = await replay(agent, [case], SimpleNamespace(repeat=2, timeout=10), Path(tmp))
            rows = [json.loads(s) for s in (Path(tmp)/"turns.jsonl").read_text("utf8").splitlines()]
            self.assertNotEqual(rows[0]["thread"], rows[1]["thread"])
            self.assertEqual(report["overall"]["turn_flow_rate"], 1, rows)
            self.assertEqual(report["overall"]["tokens_mean"], 24)
            self.assertEqual(report["overall"]["candidate_set_rate"], 1)
            self.assertEqual(rows[0]["answer"], "product four")

    def test_wrong_id_and_forbidden(self):
        row = dict(answer="x", error=None, tools=[dict(name=CLAUSE, ok=True, args={"product_id": 5})])
        score(row, dict(required_tools=[CLAUSE], forbidden_tools=[], product_id=4, evidence={"quote":"abc"}))
        self.assertFalse(row["flow_ok"])
        score(row, dict(required_tools=[], forbidden_tools=[CLAUSE]))
        self.assertFalse(row["flow_ok"])

    async def test_error_skips_rest(self):
        class Broken:
            async def astream_events(self, *args, **kwargs):
                raise TimeoutError
                yield
        turn = dict(user="hello", expected=dict(required_tools=[], forbidden_tools=[]))
        case = dict(id="test", category="test", turns=[turn, turn])
        with tempfile.TemporaryDirectory() as tmp:
            report = await replay(Broken(), [case], SimpleNamespace(repeat=1, timeout=1), Path(tmp))
            self.assertEqual(report["overall"]["errors"], 2)
            self.assertEqual(report["overall"]["case_flow_rate"], 0)
