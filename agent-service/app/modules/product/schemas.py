from decimal import Decimal

from pydantic import field_validator

from app.common.schemas import BaseSchema


class ProductResponse(BaseSchema):
    """保险产品响应结果

    可空字段与数据库 / ORM 保持一致（image_url、description、highlights 均允许 NULL），
    否则查到空值时会抛 ResponseValidationError 导致 500。
    """
    id: int
    name: str
    clause_name: str
    category: str
    insurer: str
    image_url: str | None
    description: str | None
    min_premium: Decimal | None
    max_premium: Decimal | None
    target_group: str | None
    highlights: list[str] | None
    status: str

    @field_validator("highlights", mode="before")
    @classmethod
    def normalize_highlights(cls, value: list[str] | None)->list[str]:
        return value or []

