from langchain_core.messages import AIMessage, BaseMessage
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.types import Command

from .chitchat import init_chitchat_agent
from .insurance_advisor import init_insurance_advisor
from .intent_router import router
from .schemas import InsuranceAgentState, Intent


def find_previous_ai_message(
        messages: list[BaseMessage],
)->str:
    for message in reversed(messages[:-1]):
        if not isinstance(message, AIMessage):
            continue
        if message.tool_calls:
            continue
        if message.text:
            return message.text
    return ""


def route_node(state: InsuranceAgentState) -> Command[Intent]:
    previous_workflow = state.get("active_workflow", "")
    messages = state.get("messages")
    query = messages[-1].content
    previous_ai_message = find_previous_ai_message(messages)
    context = f"上一轮工作流：{previous_workflow}\n上一轮ai_message：{previous_ai_message}"
    result = router.route(query, context)

    if isinstance(result, str):
        return Command(
            update={
                "messages": [AIMessage(content=result)],
                "active_workflow": "chitchat",
                "previous_workflow": previous_workflow
            },
            goto=END
        )

    return Command(
        update={
            "active_workflow": result.intent,
            "previous_workflow": previous_workflow
        },
        goto=result.intent
    )

def claim_node(state: InsuranceAgentState):
    return {
        "messages": [
            AIMessage("")
        ]
    }

def human_handoff_node(state: InsuranceAgentState):
    return {
        "messages": [
            AIMessage("")
        ]
    }


def fallback_node(state: InsuranceAgentState):
    return {
        "messages": [
            AIMessage("不知道您要干嘛")
        ]
    }

async def init_insurance_agent(check_pointer):
    builder = StateGraph(InsuranceAgentState)

    builder.add_node("route", route_node)
    builder.add_node("recommendation_plan", init_insurance_advisor())
    builder.add_node("chitchat", init_chitchat_agent())
    builder.add_node("claim", claim_node)
    builder.add_node("human_handoff", human_handoff_node)
    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "route")
    builder.add_edge("recommendation_plan", END)
    builder.add_edge("chitchat", END)
    builder.add_edge("claim", END)
    builder.add_edge("human_handoff", END)
    builder.add_edge("fallback", END)

    return builder.compile(
        checkpointer=check_pointer,
    )






