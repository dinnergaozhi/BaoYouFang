from typing import Literal
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["approve", "reject"]
    reject_reason: str | None = Field(None, max_length=500)

    @model_validator(mode="after")
    def validate_reason(self):
        if self.action == "approve" and self.reject_reason is not None:
            raise ValueError("确认方案时不能提交拒绝原因")
        return self


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    thread_id: UUID
    message: str | None = Field(None, min_length=1)
    decision: Decision | None = None

    @model_validator(mode="after")
    def exclusive_input(self):
        if (self.message is None) == (self.decision is None):
            raise ValueError("请提交消息或确认操作中的一项")
        return self
