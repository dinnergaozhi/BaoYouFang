import asyncio

from app.core.exceptions import ApplicationError


class CheckpointUnavailable(ApplicationError):
    status_code = 503
    code = "CHECKPOINT_UNAVAILABLE"
    message = "会话存储暂不可用，请稍后重试"


async def checkpoint_call(operation):
    try:
        return await asyncio.wait_for(operation, timeout=10)
    except Exception as exc:
        raise CheckpointUnavailable() from exc
