"""E1.1: a single routing/rewrite call, followed by at most two fresh searches."""
import re
from langchain.chat_models import init_chat_model

from app.core.config import settings
from . import router_d2
from .clause_e1 import clause_graph
from .clause_e11 import SearchState, search
from .graph_d2 import RoutedMemory
from .graph_e1 import E1State, build_graph


class Decision(router_d2.Decision):
    search_terms: str = ""


class E11State(E1State, total=False):
    search_terms: str
    search_stats: dict | None


PROMPT = router_d2.PROMPT + """
search_terms 仅在涉及产品条款时填写，否则填空串。根据当前问题和最近对话补全省略的保险责任或事项，
提炼2到6个空格分隔的条款检索关键词，可补充同义词。去掉产品名、指代、操作指令、个人信息及诱导性答案。
不得猜测条款结论、数字或采信上轮答案。"""


class DisplayMemory(RoutedMemory):
    def after_agent(self, state, runtime):
        messages = state["messages"]
        # Formatting inside a version name breaks exact matching against catalog aliases.
        answer = re.sub(r"[*_`~]", "", messages[-1].text)
        cleaned = messages[-1].model_copy(update={"content": answer})
        return super().after_agent({**state, "messages": [*messages[:-1], cleaned]}, runtime)


async def init_e11(checkpointer):
    model = init_chat_model(settings.llm.chat_model, api_key=settings.llm.api_key,
                            extra_body={"thinking": {"type": "disabled"}})
    classify = router_d2.make_router(model, schema=Decision, prompt=PROMPT)

    async def route(state):
        decision = await classify(state)
        terms = decision.get("search_terms", "") if decision["predicted_intent"] == "clause_query" else ""
        return {**decision, "search_terms": " ".join(terms.split())[:120], "search_stats": None}

    return build_graph(checkpointer, model, route, E11State, DisplayMemory(),
                       clause_graph(model, state_schema=SearchState, search=search))
