from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .models import ChatThread


class ChatThreadRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(self, chat_thread: ChatThread) -> None:
        self.session.add(chat_thread)

    async def query_by_user_id(
            self,
            user_id: int
    )->list[ChatThread]:
        result = await self.session.scalars(
            select(ChatThread)
            .where(ChatThread.user_id == user_id)
            .order_by(
                ChatThread.updated_at.desc(),
                ChatThread.created_at.desc()
            )
        )
        return result.all()

    async def required_owner(
            self,
            user_id: int,
            thread_id: UUID
    ) -> ChatThread | None:
        """校验指定对话是否属于指定用户"""
        chat_thread = await self.session.scalar(
            select(ChatThread)
            .where(ChatThread.user_id == user_id, ChatThread.id == thread_id)
        )
        return chat_thread

    async def delete(
            self,
            thread: ChatThread
    ) -> None:
        await self.session.delete(thread)