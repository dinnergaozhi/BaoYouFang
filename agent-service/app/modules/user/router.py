from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ApplicationError
from app.infra.database import get_session
from app.middleware.auth import CurrentUser
from app.modules.user.models import User
from app.modules.user.schemas import LoginRequest, LoginResponse, UserRegisterRequest, UserResponse
from app.modules.user.service import UserService

router = APIRouter(prefix="/api/v1/auth", tags=["用户认证"])


def get_user_service(session: AsyncSession = Depends(get_session)) -> UserService:
    return UserService(session)


@router.post("/register", response_model=UserResponse, status_code=201)
async def register(
    request: UserRegisterRequest,
    service: UserService = Depends(get_user_service),
) -> User:
    try:
        return await service.register(request)
    except ApplicationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/login", response_model=LoginResponse)
async def login(
    request: LoginRequest,
    service: UserService = Depends(get_user_service),
) -> LoginResponse:
    try:
        return await service.login(request)
    except ApplicationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.get("/me", response_model=UserResponse)
async def me(user: CurrentUser) -> User:
    return user
