import asyncio
import re
from uuid import uuid4

from fastapi import HTTPException
from fastapi.sse import ServerSentEvent
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from sqlalchemy import select

from app.core.logging import get_logger
from app.modules.chat_threads.exceptions import ChatThreadNotFoundError
from app.modules.chat_threads.repository import ChatThreadRepository
from app.modules.product.models import Product
from app.infra.checkpoint_calls import checkpoint_call

logger = get_logger(__name__)


class ChatService:
    def __init__(self, agent, session):
        self.agent = agent
        self.db = session

    async def prepare(self, request, user_id):
        tid = request.thread_id
        config = {"configurable": {"thread_id": str(tid), "user_id": user_id}}
        async with self.db.begin():
            if not await ChatThreadRepository(self.db).required_owner(user_id, tid):
                raise ChatThreadNotFoundError()
            draft = None
            if request.message and request.message.startswith("保存方案"):
                raw = request.message[4:].strip()
                if not re.fullmatch(r"[0-9]{1,18}(?:\s*[,，]\s*[0-9]{1,18}){0,9}", raw):
                    raise HTTPException(422, "请输入保存方案和产品编号，例如“保存方案 1,2”")
                ids = list(dict.fromkeys(map(int, re.split("[,，]", raw))))
                rows = await self.db.scalars(select(Product).where(
                    Product.id.in_(ids), Product.status == "active"))
                products = {row.id: row for row in rows}
                if len(products) != len(ids):
                    raise HTTPException(404, "部分产品不存在或已下架")
                draft = {"key": str(uuid4()), "plan_name": "我的保障方案", "items": [
                    {"product_id": i, "name": products[i].name, "category": products[i].category}
                    for i in ids]}
        state = await checkpoint_call(self.agent.aget_state(config))
        if request.decision:
            if not state.interrupts:
                raise HTTPException(409, "没有待确认的方案，请刷新会话")
            data = Command(resume=request.decision.model_dump(exclude_none=True))
        else:
            if state.interrupts:
                raise HTTPException(409, "请先确认或取消当前方案")
            data = {"messages": [HumanMessage(request.message)], "draft": draft}
        return self.stream(data, config)

    async def stream(self, data, config):
        emitted = False
        try:
            events = self.agent.astream(data, config, stream_mode=["messages", "updates"])
            while True:
                try:
                    mode, payload = await asyncio.wait_for(anext(events), 90)
                except StopAsyncIteration:
                    break
                if mode == "updates":
                    for pending in payload.get("__interrupt__", ()):
                        yield ServerSentEvent(event="interrupt", data=pending.value)
                        emitted = True
                    continue
                msg, meta = payload
                if not isinstance(msg, AIMessage) or msg.tool_calls:
                    continue
                if msg.text and (emitted or msg.text.strip()):
                    emitted |= bool(msg.text.strip())
                    yield ServerSentEvent(event="message", data=msg.text)
                info = msg.additional_kwargs.get("additional_info")
                if info:
                    yield ServerSentEvent(event="additional_info", data=info)
            if not emitted:
                yield ServerSentEvent(event="message", data="暂时没有生成有效回复，请换个说法再试。")
        except Exception as exc:
            logger.error("Chat stream failed: %s", type(exc).__name__)
            detail = "回复超时，请稍后重试" if isinstance(exc, asyncio.TimeoutError) else "咨询服务暂不可用，请稍后重试"
            yield ServerSentEvent(event="error", data={"code": "CHAT_STREAM_FAILED", "detail": detail})
            return
        yield ServerSentEvent(event="done", data="END")
