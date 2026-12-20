"""HTTP regression tests. No network, live database or model required."""
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.infra.database import get_session
from app.main import app
from app.middleware.auth import get_current_user
from app.modules.chat_threads.models import ChatThread


class Database:
    """Run repository SQL in SQLite, omitting PostgreSQL row locks only."""
    def __init__(self, session):
        self.session = session

    @asynccontextmanager
    async def begin(self):
        with self.session.begin():
            yield

    async def scalar(self, query):
        return self.session.scalar(query)

    async def scalars(self, query):
        return self.session.scalars(query)

    async def execute(self, query, params):
        values = {k: str(v) if isinstance(v, UUID) else v for k, v in params.items()}
        return self.session.execute(text(str(query).replace(" FOR UPDATE", "")), values)


async def empty(*args, **kwargs):
    if False:
        yield


class ApiTests(TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", poolclass=StaticPool,
                               connect_args={"check_same_thread": False})
        self.addCleanup(engine.dispose)
        ChatThread.__table__.create(engine)
        self.tid, self.pid, self.iid = map(str, (uuid4(), uuid4(), uuid4()))
        with Session(engine) as db, db.begin():
            db.add_all([ChatThread(id=UUID(self.tid), user_id=1), ChatThread(user_id=2)])
            db.execute(text("CREATE TABLE insurance_plans(id TEXT, user_id INT, status TEXT, updated_at TEXT)"))
            db.execute(text("CREATE TABLE insurance_plan_items(id TEXT, plan_id TEXT, product_id INT, priority INT, status TEXT, updated_at TEXT)"))
            db.execute(text("CREATE TABLE products(id INT, name TEXT, category TEXT, insurer TEXT, image_url TEXT, min_premium INT)"))
            db.execute(text("INSERT INTO products(id) VALUES (1)"))
            db.execute(text("INSERT INTO insurance_plans VALUES (:p,1,'uninsured',NULL)"), {"p": self.pid})
            for item in (self.iid, str(uuid4())):
                db.execute(text("INSERT INTO insurance_plan_items VALUES (:i,:p,1,1,'uninsured',NULL)"),
                           {"i": item, "p": self.pid})

        async def session():
            with Session(engine) as db:
                yield Database(db)

        self.user = SimpleNamespace(id=2)
        self.state = SimpleNamespace(interrupts=(), values={})
        self.agent = SimpleNamespace(aget_state=AsyncMock(return_value=self.state),
                                     astream=Mock(side_effect=empty))
        overrides = patch.dict(app.dependency_overrides, {get_session: session,
                                                         get_current_user: lambda: self.user})
        overrides.start()
        self.addCleanup(overrides.stop)
        previous = getattr(app.state, "agent", None)
        app.state.agent = self.agent
        self.addCleanup(setattr, app.state, "agent", previous)
        self.client = TestClient(app, base_url="http://testserver/api/v1/")
        self.addCleanup(self.client.close)

    def chat(self, **body):
        return self.client.post("chat", json={"thread_id": self.tid, **body})

    def test_thread_isolation(self):
        url = "chat-threads/" + self.tid
        threads = self.client.get("chat-threads").json()
        self.assertEqual(len(threads), 1)
        self.assertNotEqual(threads[0]["id"], self.tid)
        for response in (self.chat(message="hello"), self.chat(decision={"action": "approve"}),
                         self.client.get(url + "/messages"), self.client.delete(url),
                         self.client.patch(url, json={"title": "changed"})):
            self.assertEqual(response.status_code, 404, response.text)
            self.assertEqual(response.json()["code"], "CHAT_THREAD_NOT_FOUND")
        self.agent.aget_state.assert_not_awaited()
        self.agent.astream.assert_not_called()
        self.user.id = 1
        self.assertEqual(self.client.get(url + "/messages").status_code, 200)

    def test_plan_isolation_and_status(self):
        url = "insurance-plans/" + self.pid
        path = lambda item: f"{url}/items/{item}/insured"
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.patch(path(self.iid)).status_code, 404)
        self.user.id = 1
        plan = self.client.get(url).json()
        self.assertEqual(plan["status"], "uninsured")
        self.assertEqual(self.client.patch(path(uuid4())).status_code, 404)
        for item, expected in zip(plan["items"], ["applying", "insured"]):
            for _ in range(2):
                self.assertEqual(self.client.patch(path(item["id"])).json()["status"], expected)

    def test_protocol(self):
        self.user.id = 1
        for body in ({}, {"message": " "}, {"decision": "approve"},
                     {"message": "a", "decision": {"action": "reject"}},
                     {"decision": {"action": "approve", "reject_reason": "x"}}):
            self.assertEqual(self.chat(**body).status_code, 422)
        self.assertEqual(self.chat(decision={"action": "approve"}).status_code, 409)
        response = self.chat(message="hello")
        self.assertIn("event: message", response.text)
        self.assertEqual(response.text.count("event: done"), 1)
        self.state.interrupts = (SimpleNamespace(value={}),)
        self.assertEqual(self.chat(message="hello").status_code, 409)
        self.chat(decision={"action": "reject", "reject_reason": "later"})
        self.assertEqual(self.agent.astream.call_args.args[0].resume["reject_reason"], "later")

    def test_failure_before_and_after_headers(self):
        self.user.id = 1
        self.agent.aget_state.side_effect = RuntimeError("private")
        response = self.chat(message="hello")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private", response.text)
        self.agent.aget_state.side_effect = None
        self.agent.astream.side_effect = TimeoutError("private")
        response = self.chat(message="hello")
        self.assertIn("event: error", response.text)
        self.assertNotIn("event: done", response.text)
        self.assertNotIn("private", response.text)

    def test_sse_events(self):
        self.user.id = 1

        async def pending(*args, **kwargs):
            yield "updates", {"__interrupt__": [SimpleNamespace(value={"plan": {}, "confirm_info": "save?"})]}

        async def approved(*args, **kwargs):
            message = AIMessage(content="saved", additional_kwargs={"additional_info": {"plan_items": []}})
            yield "messages", (message, {})

        self.agent.astream.side_effect = pending
        response = self.chat(message="hello")
        self.assertIn("event: interrupt", response.text)
        self.assertNotIn("event: message", response.text)
        self.assertIn("event: done", response.text)
        self.state.interrupts = (SimpleNamespace(value={}),)
        self.agent.astream.side_effect = approved
        response = self.chat(decision={"action": "approve"})
        events = [line for line in response.text.splitlines() if line.startswith("event:")]
        self.assertEqual(events, ["event: message", "event: additional_info", "event: done"])

    def test_probes(self):
        client = TestClient(app)
        self.addCleanup(client.close)
        with patch("app.main.probe", new_callable=AsyncMock) as probe:
            self.assertEqual(client.get("/ready").status_code, 200)
            probe.side_effect = TimeoutError()
            self.assertEqual(client.get("/ready").status_code, 503)
            self.assertEqual(client.get("/health").status_code, 200)
