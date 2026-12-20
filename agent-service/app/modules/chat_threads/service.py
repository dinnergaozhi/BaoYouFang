from uuid import UUID

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.checkpoint_calls import checkpoint_call
from app.modules.chat_threads.exceptions import ChatThreadNotFoundError
from app.modules.chat_threads.models import ChatThread
from app.modules.chat_threads.repository import ChatThreadRepository
from app.modules.chat_threads.schemas import ChatMessageResponse, ChatHistoryResponse


class ChatThreadService:
    def __init__(self, session: AsyncSession, agent):
        self.session = session
        self.repository = ChatThreadRepository(session)
        self.agent: CompiledStateGraph = agent

    async def add(self, user_id: int, title: str) -> ChatThread:
        async with self.session.begin():
            chat_thread = ChatThread(user_id=user_id, title=title)
            await self.repository.add(chat_thread)
            # flush 拿到数据库生成的 created_at / updated_at 和主键，
            # 否则在事务里直接 return，响应模型会因为时间字段为 None 而校验失败。
            await self.session.flush()
        return chat_thread

    async def query_by_user_id(self, user_id: int) -> list[ChatThread]:
        return await self.repository.query_by_user_id(user_id)

    async def rename(
            self,
            user_id: int,
            thread_id: UUID,
            title: str,
    ) -> ChatThread:
        async with self.session.begin():
            chat_thread = await self.repository.required_owner(user_id, thread_id)

            if not chat_thread:
                raise ChatThreadNotFoundError()

            chat_thread.title = title

            await self.session.flush()
            await self.session.refresh(chat_thread)
        return chat_thread

    async def delete(
            self,
            thread_id: UUID,
            user_id: int,
    ) -> None:
        async with self.session.begin():
            chat_thread = await self.repository.required_owner(user_id, thread_id)
            if not chat_thread:
                raise ChatThreadNotFoundError()
            await checkpoint_call(self.agent.checkpointer.adelete_thread(str(thread_id)))
            await self.repository.delete(chat_thread)

    async def get_chat_history(
            self,
            user_id: int,
            thread_id: UUID
    ):
        chat_thread = await self.repository.required_owner(user_id, thread_id)

        if not chat_thread:
            raise ChatThreadNotFoundError()

        config = {
            "configurable": {
                "thread_id": str(thread_id)
            }
        }

        state_snapshot = await checkpoint_call(self.agent.aget_state(config))

        messages = []

        for message in state_snapshot.values.get('messages', []):
            if isinstance(message, HumanMessage):
                role = "user"
            elif isinstance(message, AIMessage):
                role = "assistant"
            else:
                continue
            content = message.text
            if content:
                messages.append(ChatMessageResponse(
                    role=role, content=content,
                    additional_info=message.additional_kwargs.get("additional_info") if role == "assistant" else None))

        return ChatHistoryResponse(thread_id=thread_id, messages=messages,
                                   interrupt=state_snapshot.interrupts[0].value if state_snapshot.interrupts else None)