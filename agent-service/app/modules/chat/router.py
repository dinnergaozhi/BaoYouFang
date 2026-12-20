from fastapi import APIRouter, Depends, Request
from fastapi.sse import EventSourceResponse
from sqlalchemy.ext.asyncio import AsyncSession
from app.middleware.auth import CurrentUser

from app.infra.database import get_session
from app.modules.chat.schema import ChatRequest
from app.modules.chat.service import ChatService

router = APIRouter(prefix="/api/v1/chat", tags=["与AI的会话接口"])

def get_chat_service(
        http_request: Request,
        session: AsyncSession = Depends(get_session)
):
    agent = http_request.app.state.agent
    return ChatService(agent, session)

async def prepare_chat(
        user: CurrentUser,
        request: ChatRequest,
        service: ChatService = Depends(get_chat_service)
):
    return await service.prepare(request, user.id)


@router.post("", response_class=EventSourceResponse)
async def chat(stream=Depends(prepare_chat)):
    async for event in stream:
        yield event
