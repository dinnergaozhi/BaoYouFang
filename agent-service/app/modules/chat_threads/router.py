from fastapi import APIRouter, Depends, Response, status, Request
from sqlalchemy.ext.asyncio import AsyncSession

from uuid import UUID

from app.infra.database import get_session
from app.modules.chat_threads.models import ChatThread
from app.modules.chat_threads.schemas import ChatThreadResponse, ChatThreadCreate, ChatHistoryResponse
from app.modules.chat_threads.service import ChatThreadService
from app.middleware.auth import CurrentUser
router = APIRouter(prefix="/api/v1/chat-threads", tags=["会话管理的接口"])

def get_service(
        request: Request,
        session: AsyncSession = Depends(get_session),
):
    agent = request.app.state.agent
    return ChatThreadService(session, agent)

@router.post("", response_model=ChatThreadResponse)
async def create_chat_thread(
        request: ChatThreadCreate,
        user: CurrentUser,
        service: ChatThreadService = Depends(get_service),
):
    return await service.add(user.id, request.title)

@router.get("", response_model=list[ChatThreadResponse])
async def query_by_user_id(
        user: CurrentUser,
        service: ChatThreadService = Depends(get_service)
)->list[ChatThread]:
    return await service.query_by_user_id(user.id)

@router.patch("/{thread_id}", response_model=ChatThreadResponse)
async def rename_chat_thread(
        thread_id: UUID,
        request: ChatThreadCreate,
        user: CurrentUser,
        service: ChatThreadService = Depends(get_service),
):
    return await service.rename(user.id, thread_id, request.title)

@router.delete("/{thread_id}")
async def delete(
        thread_id: UUID,
        user: CurrentUser,
        service: ChatThreadService = Depends(get_service),
)->Response:
    await service.delete(thread_id, user.id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)

@router.get("/{thread_id}/messages", response_model=ChatHistoryResponse)
async def get_messages(
        thread_id: UUID,
        user: CurrentUser,
        service: ChatThreadService = Depends(get_service)
):
    return await service.get_chat_history(user.id, thread_id)
