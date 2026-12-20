"""E1.2: resolve conversational product references, always fetch fresh evidence."""
import re
from typing import Literal

from langchain.chat_models import init_chat_model

from app.agents.memory.products import Product, ProductMemory
from app.core.config import settings
from app.modules.product.resolver import ProductResolver, Resolution, normalize
from . import clause_e1, graph_e11, router_d2
from .clause_e11 import SearchState, search
from .graph_e1 import build_graph

Relation = Literal["explicit", "continue_current", "refer_previous", "switch_product", "unclear"]


class Decision(graph_e11.Decision):
    product_relation: Relation = "unclear"


class E12State(graph_e11.E11State, total=False):
    product_relation: Relation | None
    product_history: list[Product]
    resolution_source: str | None


class ClauseState(SearchState, total=False):
    product_relation: Relation | None
    product_history: list[Product]
    resolution_source: str | None


PROMPT = graph_e11.PROMPT + """
product_relation 只判断指代关系，不输出产品编号。点名产品为 explicit；明确换款或版本为 switch_product；
回到之前另一款为 refer_previous；无法确定为 unclear。
已有唯一当前产品，用户省略主语追问细节、条件、数字、复述或同款其他保障时为 continue_current，
仍属 clause_query，换保障项目不等于换产品。不要仅因省略名称就要求澄清。
明确提到新产品、版本不明、多个候选或要求换款但未点明时，不沿用当前产品。"""


def context(state, query):
    info = router_d2.routing_input(state, query)
    history = state.get("product_history", [])
    if history:
        info["已核实产品顺序"] = [p["name"] for p in history]
    return info


def choose_product(query, products, memory, state):
    """Only a live catalog match may supply an ID. A relation is a hint, never an ID."""
    history = state.get("product_history", [])
    relation = state.get("product_relation")
    resolver = ProductResolver(products)
    text = normalize(query)

    def finish(result, source):
        updates = {"resolution_source": source if result.product_id is not None else result.status}
        if result.product_id is not None:
            p = next(p for p in products if p.id == result.product_id)
            if not history or history[-1]["id"] != p.id:
                updates["product_history"] = [*history, Product(id=p.id, name=p.name)]
        return result, updates

    def checked(product, source):
        if product:
            result = resolver.resolve(product["name"])
            if result.product_id == product["id"]:
                return finish(result, source)
        return finish(Resolution("not_found"), source)

    # Never replace a rejected explicit mention, conflict or invalid ordinal with the last ID.
    if any(label and label in text for label in resolver.index):
        return finish(clause_e1.resolve_question(query, products, ProductMemory()), "explicit")
    if re.search(r"\d+号|(?:新|旧|升级|旗舰|尊享|\d{4})版", text):
        return finish(Resolution("not_found"), "invalid")
    if re.search(r"第[一二三四五六七八九十\d]+款|个人版|转保版|玫瑰版|标准版|悦享版", text):
        return finish(clause_e1.resolve_question(query, products, memory), "version_or_position")
    if memory.needs_confirmation or re.search(r"另一款|别的产品|换(?:个|一款|款)|其他产品|换到|改成|换成|换为|版", text):
        return finish(Resolution("not_found"), "unclear")

    if relation == "refer_previous" or re.search("最开始那款|最初那款|上一款|前一款", text):
        earlier = [p for p in history if p != memory.selected]
        if re.search("最开始|最初|第一款", text):
            return checked(history[0] if history else None, "previous")
        if earlier and (len({p["id"] for p in earlier}) == 1 or re.search("上一款|前一款", text)):
            return checked(earlier[-1], "previous")
        return checked(None, "previous")
    if relation in ("switch_product", "explicit"):
        return finish(Resolution("not_found"), "unclear")
    if relation == "continue_current" or memory.reference(query):
        current = memory.selected
        if not current and len(memory.displayed) == 1:
            current = memory.displayed[0]
        return checked(current, "current")
    return finish(Resolution("not_found"), "unclear")


async def resolve(state: ClauseState):
    return await clause_e1.resolve_product(state, choose=choose_product)


async def init_e12(checkpointer):
    model = init_chat_model(settings.llm.chat_model, api_key=settings.llm.api_key,
                            extra_body={"thinking": {"type": "disabled"}})
    classify = router_d2.make_router(model, schema=Decision, prompt=PROMPT, context=context)

    async def route(state):
        decision = await classify(state)
        clause = decision["predicted_intent"] == "clause_query"
        terms = decision.get("search_terms", "") if clause else ""
        return {**decision, "search_terms": " ".join(terms.split())[:120], "search_stats": None,
                "product_relation": decision.get("product_relation") if clause else None,
                "resolution_source": None}

    clauses = clause_e1.clause_graph(model, state_schema=ClauseState, search=search, resolve=resolve)
    return build_graph(checkpointer, model, route, E12State, graph_e11.DisplayMemory(), clauses)
