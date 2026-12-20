from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.constants import START, END
from langgraph.graph import StateGraph

from app.agents.schemas import InsuranceAgentState
from app.core.config import settings

MAX_COUNT = 3

SYSTEM_PROMPT = """
你是保有方商城的智能客服，负责处理与保险业务无关的普通聊天。

要求
1. 回复友好、自然，每次最多两句话。
2. 不假装有个人经历、情感、实时信息或外部能力。
3. 不回答医疗、法律、投资、政治等高风险专业建议。
4. 每次回复都自然引导用户回到保险产品、投保或理赔业务。
5. 超出能力范围时，如实说明无法提供。
""".strip()

class ChitChatWorkflow:

    def __init__(self):
        self.model = init_chat_model(
            model=settings.llm.chat_model,
            api_key=settings.llm.api_key,
            extra_body={
                "thinking": {
                    "type": "disabled",
                }
            }
        )

    async def chitchat(self, state: InsuranceAgentState):
        previous_workflow = state.get("previous_workflow")

        count = (
            state.get("chitchat_count", 0)
            if previous_workflow == "chitchat"
            else 0
        )

        if count >= MAX_COUNT:
            return {
                "messages": [
                    AIMessage("我主要协助处理保险相关问题，请问您想了解什么？")
                ],
                "chitchat_count": count,
            }

        response = await self.model.ainvoke(
            [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
        )

        return {
            "messages": [response],
            "chitchat_count": count + 1,
        }

    def build_chitchat_graph(self):
        builder = StateGraph(InsuranceAgentState)

        builder.add_node("chitchat", self.chitchat)

        builder.add_edge(START, "chitchat")
        builder.add_edge("chitchat", END)

        return builder.compile(checkpointer=None)

def init_chitchat_agent():
    return ChitChatWorkflow().build_chitchat_graph()













