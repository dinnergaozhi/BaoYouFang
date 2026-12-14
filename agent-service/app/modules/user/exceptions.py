from app.core.exceptions import ApplicationError


class UserConflictError(ApplicationError):
    status_code = 409
    code = "USER_CONFLICT"
    message = "用户名或邮箱已存在"


class InvalidCredentialsError(ApplicationError):
    status_code = 401
    code = "INVALID_CREDENTIALS"
    message = "用户名或密码错误"
