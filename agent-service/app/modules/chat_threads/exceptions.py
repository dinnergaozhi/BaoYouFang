from app.core.exceptions import ApplicationError


class ChatThreadNotFoundError(ApplicationError):
    """查找的对话不存在 或者 不属于当前用户"""
    status_code = 404
    code = "CHAT_THREAD_NOT_FOUND"
    message = "会话不存在或已被删除"
