from fastapi.sse import ServerSentEvent
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.modules.chat.schema import ChatRequest
from app.modules.chat_threads.exceptions import ChatThreadNotFoundError
from app.modules.chat_threads.repository import ChatThreadRepository


class ChatService:
    def __init__(
            self,
            agent: CompiledStateGraph,
            session: AsyncSession
    ):
        self.agent = agent
        self.repository = ChatThreadRepository(session)

    async def chat(
            self,
            request: ChatRequest,
            user_id: int
    ):
        chat_threads = await self.repository.required_owner(user_id, request.thread_id)

        if not chat_threads:
            raise ChatThreadNotFoundError

        _input = {
            "messages": [
                HumanMessage(request.message)
            ]
        }
        _config = {
            "configurable": {
                "thread_id": request.thread_id
            }
        }
        stream = await self.agent.astream_events(
            _input,
            _config,
            version="v3"
        )

        async for event in stream:
            method = event['method']
            if method == 'messages':
                data = event['params']['data'][0]
                if isinstance(data, AIMessage):
                    yield ServerSentEvent(data=data.text, event="message")
                elif data.get('delta') and data['delta'].get('text'):
                    yield ServerSentEvent(data=data['delta'].get('text'), event="message")

        yield ServerSentEvent(data="END", event="done")