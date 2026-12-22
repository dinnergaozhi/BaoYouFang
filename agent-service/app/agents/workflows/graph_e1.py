"""E1 uses D2 routing and nodes, replacing only the clause_query path."""
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph

from app.agents.chitchat import init_chitchat_agent
from app.agents.insurance_advisor import SYSTEM_PROMPT
from app.agents.orchestrator import claim_node, human_handoff_node, router_error_node
from app.agents.tools import query_candidate_products, retrieve_insurance_clause
from app.core.config import settings
from .clause_e1 import clause_graph
from .graph_d2 import RoutedMemory, refuse_node, social_node
from .router_d2 import D2State, make_router


class E1State(D2State, total=False):
    clause_status: str | None
    clause_product_id: int | None
    pending_clause_question: str | None


async def init_e1(checkpointer):
    model = init_chat_model(settings.llm.chat_model, api_key=settings.llm.api_key,
                            extra_body={"thinking": {"type": "disabled"}})
    classify = make_router(model)
    return build_graph(checkpointer, model, classify, E1State, RoutedMemory(), clause_graph(model))


def build_graph(checkpointer, model, classify, state_schema, middleware, clauses, *, enable_plans=False):

    async def route(state):
        decision = await classify(state)
        if decision["predicted_intent"] == "clause_query":
            decision["active_workflow"] = "clause_workflow"
        else:
            decision["pending_clause_question"] = None
        return {**decision, "clause_status": None, "clause_product_id": None}

    advisor = create_agent(
        model=model, tools=[query_candidate_products, retrieve_insurance_clause],
        middleware=[middleware], system_prompt=SYSTEM_PROMPT, checkpointer=None,
    )
    graph = StateGraph(state_schema)
    graph.add_node("route", route)
    if enable_plans:
        from app.agents.orchestrator import confirm_plan
        graph.add_node("confirm_plan", confirm_plan)
        graph.add_edge("confirm_plan", END)
        graph.add_conditional_edges(START, lambda s: bool(s.get("draft")),
                                    {True: "confirm_plan", False: "route"})
    else:
        graph.add_edge(START, "route")
    nodes = {
        "clause_workflow": clauses,
        "advisor": advisor, "chitchat": init_chitchat_agent(), "social": social_node,
        "claim": claim_node, "human_handoff": human_handoff_node, "refuse": refuse_node,
        "router_error": router_error_node,
    }
    for name, node in nodes.items():
        graph.add_node(name, node)
        graph.add_edge(name, END)
    graph.add_conditional_edges("route", lambda s: s["active_workflow"], list(nodes))
    return graph.compile(checkpointer=checkpointer)
