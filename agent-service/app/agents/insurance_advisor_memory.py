"""Opt-in single-agent experiment. Persistence uses the caller's thread checkpointer."""
import json
from dataclasses import asdict
from typing import NotRequired

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agents.insurance_advisor import SYSTEM_PROMPT
from app.agents.memory.products import Observation, ProductMemory
from app.agents.tools import query_candidate_products, retrieve_insurance_clause
from app.core.config import settings


class MemoryState(AgentState):
    product_memory: NotRequired[dict]


def observations(messages):
    calls = {}
    for message in messages:
        if isinstance(message, AIMessage):
            calls.update({call["id"]: call for call in message.tool_calls})
        if not isinstance(message, ToolMessage) or message.status == "error":
            continue
        call = calls.get(message.tool_call_id)
        if not call:
            continue
        try:
            result = json.loads(message.text)
        except ValueError:
            continue
        yield Observation(call["name"], call["args"], result)


class ProductMemoryMiddleware(AgentMiddleware):
    state_schema = MemoryState

    async def awrap_model_call(self, request, handler):
        memory = ProductMemory(**request.state.get("product_memory", {}))
        question = next(m.text for m in reversed(request.messages) if isinstance(m, HumanMessage))
        extra = memory.prompt(question)
        if extra:
            system = SystemMessage(content=request.system_message.text + extra)
            request = request.override(system_message=system)
        return await handler(request)

    def after_agent(self, state, runtime):
        messages = state["messages"]
        start = next(i for i in reversed(range(len(messages))) if isinstance(messages[i], HumanMessage))
        memory = ProductMemory(**state.get("product_memory", {}))
        memory.update(list(observations(messages[start+1:])), messages[-1].text)
        return {"product_memory": asdict(memory)}


async def init_insurance_advisor_with_memory(checkpointer):
    model = init_chat_model(
        model=settings.llm.chat_model,
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )
    return create_agent(
        model=model,
        tools=[query_candidate_products, retrieve_insurance_clause],
        system_prompt=SYSTEM_PROMPT,
        middleware=[ProductMemoryMiddleware()],
        checkpointer=checkpointer,
    )
