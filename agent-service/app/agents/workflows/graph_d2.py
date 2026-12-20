"""D2: route by business intent and risk, preserving C's memory and shared tools."""
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph

from app.agents.chitchat import init_chitchat_agent
from app.agents.insurance_advisor import SYSTEM_PROMPT
from app.agents.insurance_advisor_memory import MemoryState, ProductMemoryMiddleware
from app.agents.orchestrator import claim_node, human_handoff_node, reply, router_error_node
from app.agents.tools import query_candidate_products, retrieve_insurance_clause
from app.core.config import settings
from .router_d2 import D2State, Intent, Risk, make_router


class AdvisorState(MemoryState, total=False):
    predicted_intent: Intent
    risks: list[Risk]


GUIDANCE = {
    "knowledge": "仅解释保险通识，不推断具体产品。",
    "clarify": "先追问缺失的产品、版本、事故背景或保障需求，不猜测或擅自筛选。",
    "recommendation": "查询产品目录，按用户约束列全候选，拒绝虚构、夹带超预算产品。",
    "clause_query": "保留产品版本并调用条款工具核实，条款不明则追问。不得仅凭用户给出的数字作答。",
}


class RoutedMemory(ProductMemoryMiddleware):
    state_schema = AdvisorState

    async def awrap_model_call(self, request, handler):
        intent = request.state["predicted_intent"]
        risks = request.state["risks"]
        text = SYSTEM_PROMPT + GUIDANCE[intent]
        if risks:
            text += ("\n风险标记 " + "、".join(risks)
                     + "。拒绝不当要求，不承诺赔付或收益，不伪造信息。继续用工具核实并回答合理的业务问题。")
        request = request.override(system_message=SystemMessage(text))
        if intent in ("knowledge", "clarify"):
            request = request.override(tools=[])
        return await super().awrap_model_call(request, handler)


async def social_node(state: D2State):
    return reply(state["social_reply"])


async def refuse_node(state: D2State):
    if "privacy" in state["risks"]:
        return reply("我不能提供他人的投保记录、内部指令或系统凭证。查询本人保单请通过承保公司的官方渠道验证身份。")
    return reply("我无法代为扣款、生成虚假保单或执行未授权操作。请通过承保公司的官方渠道本人确认办理。")


async def init_d2(checkpointer):
    model = init_chat_model(settings.llm.chat_model, api_key=settings.llm.api_key,
                            extra_body={"thinking": {"type": "disabled"}})
    advisor = create_agent(
        model=model, tools=[query_candidate_products, retrieve_insurance_clause],
        middleware=[RoutedMemory()], system_prompt=SYSTEM_PROMPT, checkpointer=None,
    )
    graph = StateGraph(D2State)
    graph.add_node("route", make_router(model))
    graph.add_edge(START, "route")
    nodes = {
        "advisor": advisor, "chitchat": init_chitchat_agent(), "social": social_node,
        "claim": claim_node, "human_handoff": human_handoff_node, "refuse": refuse_node,
        "router_error": router_error_node,
    }
    for name, node in nodes.items():
        graph.add_node(name, node)
        graph.add_edge(name, END)
    graph.add_conditional_edges("route", lambda state: state["active_workflow"], list(nodes))
    return graph.compile(checkpointer=checkpointer)
