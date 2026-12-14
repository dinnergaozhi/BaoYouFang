from app.core.exceptions import ApplicationError


class ChatThreadNotFoundError(ApplicationError):
    """查找的对话不存在 或者 不属于当前用户"""
    status_code = 400
    code = "CHAT_THREAD_NOT_FOUND"
    message = "当前对话不存在 或者 不属于当前用户"
