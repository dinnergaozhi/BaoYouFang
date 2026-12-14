# app/core/jwt.py
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from jwt.exceptions import PyJWTError

from app.core.config import settings


def _create_token(data: dict[str, Any], expires_delta: timedelta, token_type: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        **data,
        "type": token_type,                        # 区分 access / refresh，防止互相冒用
        "iat": now,
        "exp": now + expires_delta,
    }
    return jwt.encode(payload, settings.jwt.jwt_secret, algorithm=settings.jwt.jwt_algorithm)


def create_access_token(user_id: int, role: str = "user") -> str:
    return _create_token(
        {"sub": str(user_id), "role": role},
        timedelta(minutes=settings.jwt.access_token_expire_minutes),
        "access",
    )


def create_refresh_token(user_id: int) -> str:
    return _create_token(
        {"sub": str(user_id)},
        timedelta(days=settings.jwt.refresh_token_expire_days),
        "refresh",
    )


def decode_token(token: str, expected_type: str) -> dict[str, Any]:
    """验签 + 过期校验 + 类型校验，失败统一抛 PyJWTError。"""
    payload = jwt.decode(
        token,
        settings.jwt.jwt_secret,
        algorithms=[settings.jwt.jwt_algorithm],
        options={"require": ["exp", "sub"]},      # 强制要求关键字段存在
    )
    if payload.get("type") != expected_type:
        raise PyJWTError(f"expected token type '{expected_type}'")
    return payload