from typing import Literal, NotRequired

from langgraph.graph import MessagesState
from pydantic import BaseModel, Field

Intent = Literal[
    "chitchat",
    "recommendation_plan",
    "clause_query",
    "claim",
    "human_handoff",
    "fallback",
]

class RouteResult(BaseModel):
    """意图识别结果"""
    intent: Intent = Field(description="本轮消息应该进入的工作流")
    reason: str = Field(description="判断该意图的理由")


BusinessIntent = Literal["recommendation_plan", "clause_query", "claim", "human_handoff"]
RouteSource = Literal["social", "confirmation", "model", "error"]


class InsuranceAgentState(MessagesState):
    """保险顾问主graph状态"""
    product_memory: NotRequired[dict]
    pending_clause_question: NotRequired[str | None]
    draft: NotRequired[dict | None]
    previous_workflow: NotRequired[Intent | None]
    active_workflow: NotRequired[Intent | None]
    business_context: NotRequired[BusinessIntent | None]
    route_source: NotRequired[RouteSource]
    route_error: NotRequired[str | None]
    chitchat_count: NotRequired[int]
