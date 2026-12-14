from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from pwdlib.exceptions import UnknownHashError

from app.core.config import settings
from app.core.jwt import create_access_token
from app.core.secrete import hash_password, verify_password
from app.modules.user.exceptions import InvalidCredentialsError, UserConflictError
from app.modules.user.models import User
from app.modules.user.repository import UserRepository
from app.modules.user.schemas import LoginRequest, LoginResponse, UserRegisterRequest


class UserService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.repository = UserRepository(session)

    async def register(self, request: UserRegisterRequest) -> User:
        try:
            async with self.session.begin():
                if await self.repository.get_by_username(request.username):
                    raise UserConflictError()
                user = User(
                    username=request.username,
                    email=request.email,
                    password_hash=hash_password(request.password),
                    display_name=request.display_name,
                    status="active",
                )
                await self.repository.add(user)
        except IntegrityError:
            raise UserConflictError() from None
        return user

    async def login(self, request: LoginRequest) -> LoginResponse:
        user = await self.repository.get_by_username(request.username)
        if user is None or user.status != "active" or not self._verify_password(request, user):
            raise InvalidCredentialsError()

        return LoginResponse(
            access_token=create_access_token(user.id),
            expires_in=settings.jwt.access_token_expire_minutes * 60,
            user=user,
        )

    async def get_current_user(self, user_id: int) -> User | None:
        user = await self.repository.get_by_id(user_id)
        if user is None or user.status != "active":
            return None
        return user

    @staticmethod
    def _verify_password(request: LoginRequest, user: User) -> bool:
        try:
            return verify_password(request.password, user.password_hash)
        except (UnknownHashError, ValueError, TypeError):
            # Legacy/demo rows may contain a non-Argon2 placeholder hash.
            return False
