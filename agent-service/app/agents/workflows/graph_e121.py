"""Opt-in E1.2.1. Share E1.2's catalog checks and E1.1's fresh retrieval."""
import re

from langchain.chat_models import init_chat_model

from app.core.config import settings
from app.modules.product.resolver import normalize
from . import clause_e1, graph_e11, graph_e12, router_e121
from .clause_e11 import search
from .graph_e1 import build_graph


class E121State(graph_e12.E12State, total=False):
    route_trace: dict
    answer_status: str | None


class ClauseState(graph_e12.ClauseState, total=False):
    answer_status: str | None


# Remove a switch verb only when its object is a topic. Other switch requests
# still pass through E1.2's catalog, version, ordinal and ambiguity checks.
TOPIC_CHANGE = re.compile(
    r"换(?:一)?个(?=问题|话题)|"
    r"(?:换到|换成|换为|改成|改问|转到|改为)(?:问问?|看看?|查查?|聊聊?)?"
    r"(?=(?:付款|支付|理赔|缴费|给付|免责|等待期|免赔额|保障范围|报案|赔付|审核|复核|"
    r"申请材料|责任免除|保险责任|保单贷款|现金价值|退保|续保|宽限期|犹豫期|第\d+条))"
)
NEW_PRODUCT = re.compile(r"另(?:一)?(?:款|份|个产品)|其他(?:保险|产品)|别的(?:保险|产品)|换一?款|换个(?:保险|产品)")


def choose_product(query, products, memory, state):
    text = normalize(query)
    cleaned = TOPIC_CHANGE.sub("", text)
    if cleaned != text and not NEW_PRODUCT.search(text):
        # Only change the text used for product resolution. The retriever and
        # the answer model keep the original question.
        if memory.selected and not memory.needs_confirmation:
            state = {**state, "product_relation": "continue_current"}
        query = cleaned
    elif NEW_PRODUCT.search(text):
        state = {**state, "product_relation": "switch_product"}
    return graph_e12.choose_product(query, products, memory, state)


async def resolve(state: ClauseState):
    return await clause_e1.resolve_product(state, choose=choose_product)


async def init_e121(checkpointer):
    model = init_chat_model(settings.llm.chat_model, api_key=settings.llm.api_key,
                            extra_body={"thinking": {"type": "disabled"}})
    clauses = clause_e1.clause_graph(model, state_schema=ClauseState, search=search,
                                     resolve=resolve, trace_answer=True)
    return build_graph(checkpointer, model, router_e121.make_router(model), E121State,
                       graph_e11.DisplayMemory(), clauses)
