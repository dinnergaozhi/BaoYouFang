import json
import re
from typing import Literal, TypeGuard

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.types import Command, interrupt
from langchain_core.runnables import RunnableConfig
from fastapi.encoders import jsonable_encoder
from app.infra.database import AsyncSessionFactory
from app.modules.plans import save_plan

from app.core.logging import get_logger
from .evidence import is_payout
from app.modules.product.resolver import ALIASES, normalize
from .chitchat import init_chitchat_agent
from .insurance_advisor import init_insurance_advisor
from .intent_router import match_social_intent, normalize_message, response_by_social_intent, router
from .schemas import BusinessIntent, InsuranceAgentState, Intent, RouteSource

logger = get_logger(__name__)
BUSINESS: tuple[BusinessIntent, ...] = ("recommendation_plan", "clause_query", "claim", "human_handoff")
CONFIRMATION = re.compile(r"(?:好[的呀啊哦吧]?|是的?|对的?|没错|确认|可以|行|嗯嗯?|继续|就这个|同意)(?:谢谢[你您]?)?")


def is_business(value: Intent | None) -> TypeGuard[BusinessIntent]:
    return value in BUSINESS


def recent_dialogue(messages: list[BaseMessage]) -> list[dict[str, str]]:
    """Only user-visible dialogue, capped at three recent exchanges."""
    history = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage) and not message.tool_calls:
            role = "assistant"
        else:
            continue
        text = message.text.strip()
        if text:
            if len(text) > 600:
                text = text[:300] + "…" + text[-299:]
            history.append({"role": role, "text": text})
        if len(history) == 6:
            break
    return history[::-1]


async def route_node(state: InsuranceAgentState) -> Command[Intent | Literal["router_error", "confirm_plan", "__end__"]]:
    if state.get("draft"):
        return Command(goto="confirm_plan")
    previous = state.get("active_workflow") or None
    business = state.get("business_context")
    if is_business(previous):
        business = previous
    messages = state["messages"]
    query = messages[-1].text.strip() if messages and isinstance(messages[-1], HumanMessage) else ""
    normalized = normalize_message(query)
    social = match_social_intent(query)
    update = {"previous_workflow": previous, "route_error": None}
    source: RouteSource
    intent: Intent

    if social:
        # A courtesy exchange must not erase the product or claim being discussed.
        return Command(update={
            **update, "active_workflow": "chitchat", "route_source": "social",
            "business_context": None if social == "goodbye" else business,
            "messages": [AIMessage(content=response_by_social_intent(social))],
        }, goto=END)

    if business and CONFIRMATION.fullmatch(normalized):
        intent, source = business, "confirmation"
    else:
        context = json.dumps({
            "previous_workflow": previous,
            "business_context": business,
            "dialogue": recent_dialogue(messages[:-1]),
        }, ensure_ascii=False)
        try:
            decision = await router.route(query, context)
            intent, source = decision.intent, "model"
        except Exception as exc:
            # Never classify an upstream failure as an unclear user request.
            error = type(exc).__name__
            logger.error("意图路由失败", error_type=error, previous_workflow=previous)
            return Command(update={
                **update, "active_workflow": previous, "business_context": business,
                "route_source": "error", "route_error": error,
            }, goto="router_error")

    product_question = (
        intent in {"fallback", "chitchat"} and re.search("哪些|什么|多少|如何|怎么|是否", query)
        and any(normalize(label) in normalize(query)
                for name, aliases in ALIASES.items() for label in (name, *aliases))
    )
    if intent != "human_handoff" and (product_question or is_payout(query)
                                      or re.search("免责条款|责任免除|等待期|免赔额", query)):
        intent = "clause_query"
    if intent != "clause_query":
        update.update(product_memory={}, pending_clause_question=None)
    logger.info("意图路由完成", intent=intent, source=source)
    return Command(update={
        **update, "active_workflow": intent, "route_source": source,
        "business_context": intent if is_business(intent) else None,
        "chitchat_count": state.get("chitchat_count", 0) if intent == "chitchat" else 0,
    }, goto=intent)


def reply(text: str):
    return {"messages": [AIMessage(content=text)]}


async def claim_node(state: InsuranceAgentState):
    query = state["messages"][-1].text
    if re.search("进度|到哪|到账|审核结果|查案件", query):
        return reply("我无法直接查询您的理赔进度。请在承保公司的官方 App 或小程序中查找理赔记录，"
                     "也可以通过保单上的客服电话核实，联系时备好报案号。")
    if re.search("材料|资料|凭证|单据", query) or state.get("previous_workflow") == "claim":
        for kind, items in (("医疗", "病历、费用清单、发票及医保结算记录"),
                            ("意外", "事故经过证明、就诊记录及相关票据"),
                            ("重疾", "诊断证明、检查报告及病理资料")):
            if kind in query:
                return reply(f"办理{kind}理赔时，可向承保公司确认是否需要{items}，"
                             "以及原件或电子件的具体要求。请以该案件的正式材料清单为准。")
    if re.search("材料|资料|凭证|单据", query):
        return reply("理赔材料请以承保公司针对该案件提供的清单为准。请告诉我是医疗、意外还是重疾理赔，"
                     "我可以帮您梳理需要向保险公司确认的事项。请勿在聊天中上传证件或病历。")
    return reply("如需报案，请通过保单上的承保公司客服电话或官方 App 提交申请。"
                 "我无法代为报案。您想了解报案流程、准备材料，还是查询已有案件的进度？")


async def human_handoff_node(state: InsuranceAgentState):
    return reply("当前聊天暂不支持直接转接人工，尚未创建工单。请拨打保单上列出的承保公司客服热线，"
                 "或在其官方 App 中选择人工客服。如需投诉，可请客服登记并提供受理编号。")


async def fallback_node(state: InsuranceAgentState):
    return reply("您想了解保险推荐、某款产品的条款、理赔流程，还是联系人工客服？请补充一下具体需求。")


async def router_error_node(state: InsuranceAgentState):
    return reply("当前咨询服务暂时不可用，请稍后重发刚才的问题。如需及时报案，请直接联系保单上的承保公司客服。")


async def confirm_plan(state: InsuranceAgentState, config: RunnableConfig):
    draft = state["draft"]
    decision = interrupt({"plan": draft, "confirm_info": "确认保存这些产品？保存方案不会购买保险。",
                          "action": ["approve", "reject"]})
    if decision["action"] == "approve":
        async with AsyncSessionFactory.begin() as db:
            plan = await save_plan(db, config["configurable"]["user_id"], draft)
        message = AIMessage(content="已保存保险方案，尚未投保。", additional_kwargs={
            "additional_info": jsonable_encoder({"plan_items": plan["items"]})})
    else:
        message = AIMessage(content="已取消保存方案。")
    return {"draft": None, "messages": [message]}


async def init_insurance_agent(check_pointer):
    from app.agents.workflows.clause_e1 import clause_graph
    from app.agents.workflows.clause_e11 import SearchState, search
    from app.agents.insurance_advisor import advisor_model

    builder = StateGraph(InsuranceAgentState)
    builder.add_node("route", route_node)
    builder.add_node("confirm_plan", confirm_plan)
    builder.add_edge("confirm_plan", END)
    advisor = await init_insurance_advisor(checkpointer=None)
    builder.add_node("recommendation_plan", advisor)
    builder.add_node("chitchat", init_chitchat_agent())
    builder.add_node("clause_query", clause_graph(advisor_model(), state_schema=SearchState, search=search))
    builder.add_node("claim", claim_node)
    builder.add_node("human_handoff", human_handoff_node)
    builder.add_node("fallback", fallback_node)
    builder.add_node("router_error", router_error_node)
    builder.add_edge(START, "route")
    for node in (*BUSINESS, "chitchat", "fallback", "router_error"):
        builder.add_edge(node, END)
    return builder.compile(checkpointer=check_pointer)
