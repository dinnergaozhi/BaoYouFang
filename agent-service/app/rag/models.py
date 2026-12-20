from uuid import UUID

from sqlalchemy import BigInteger, String, Text, ARRAY
from sqlalchemy.orm import mapped_column, Mapped
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

from app.common.models import Base, CreateAtMixin


class ParentChunk(Base, CreateAtMixin):
    """父知识块"""
    __tablename__ = "parent_chunks"

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
    )

    product_id: Mapped[int] = mapped_column(BigInteger)

    clause_name: Mapped[str] = mapped_column(String(300))

    version: Mapped[str | None] = mapped_column(String(64))

    section_path: Mapped[list[str]] = mapped_column(
        ARRAY(Text),
        default=list,
    )

    content: Mapped[str] = mapped_column(Text)