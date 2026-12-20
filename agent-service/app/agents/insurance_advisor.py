from typing import cast

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph.state import CompiledStateGraph

from app.agents.tools import query_candidate_products
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """
你是“保有方”的智能保险顾问。
你需要使用专业、准确、容易理解的语言回答用户的保险问题。
当信息不足时，应先向用户追问，不要编造保险产品或保障内容。
涉及具体条款和赔付时，请用户单独提供产品全名、版本和条款问题，不可给出条款结论。
"""

def advisor_model():
    return cast(BaseChatModel, init_chat_model(
        model=settings.llm.chat_model,
        api_key=settings.llm.api_key,
        extra_body = {"thinking": {"type": "disabled"}},
    ))

async def init_insurance_advisor(checkpointer) -> CompiledStateGraph:
    model = advisor_model()
    tools: list[BaseTool] = [query_candidate_products]

    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )
    logger.info("agent初始化成功")

    return agent
