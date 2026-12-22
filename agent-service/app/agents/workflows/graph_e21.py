"""E2.1 changes only the clause answer stage of E2."""
import json
import re

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.agents.evidence import Answer, Statement, validated_answer
from app.agents.orchestrator import reply
from app.core.logging import get_logger
from . import graph_e2
from .clause_e1 import PROMPT


class MemoryState(graph_e2.MemoryState, total=False):
    answer_trace: list[dict]


class ClauseState(graph_e2.ClauseState, total=False):
    answer_trace: list[dict]


INSTRUCTIONS = PROMPT + """
目录绑定由系统核验。商城展示名、文件名和正文标题可能不同，按目录产品ID和绑定文档确定来源。
不要仅因名称不同而拒答、推断产品不符或要求用户更名。对用户使用商城名。
共用文档时仅适用当前产品和计划，不得忽略正文明确限定的适用范围或相互矛盾的规定。
先回答问题，再写必要条件。问题中的产品指代以目录绑定为准，检索词只提示主题，不能当作事实。
问条款规则、时限、计算示例时，只需核实所问规则及其限制，无需个案资料或其他无关条款。
逐项核对正文，保留边界、例外和单位。只在有直接依据时回答，不得把相似责任的金额套给未记载项目。
无直接依据时返回 sufficient=false 和空 statements。不能从片段未提及推断整个合同没有该责任。
有依据时 sufficient=true 且 statements 非空。每项 source_ids 仅复制支持该项的短标签，如 ["S1"]。
短标签仅放在 source_ids 数组，正文不得含标签、方括号或页码。"""


def bind_sources(state):
    chunks = state["evidence"]
    pid, document = state["clause_product_id"], state["document_id"]
    if not chunks or not pid or not document or not state["clause_name"]:
        return None
    version = chunks[0].get("version")
    seen = set()
    passages = []
    for i, chunk in enumerate(chunks, 1):
        key = chunk.get("source_id")
        if (not key or key in seen or not version or chunk.get("version") != version
                or chunk.get("product_id") != pid or chunk.get("document_id") != document
                or chunk.get("clause_name", document) != document or not chunk.get("chunk_id")
                or not chunk.get("content", "").strip()):
            return None
        seen.add(key)
        passages.append(dict(source_id=f"S{i}", section_path=chunk["section_path"],
                             content=chunk["content"]))
    return {"目录绑定": {"产品ID": pid, "商城名": state["clause_name"], "文档": document},
            "问题": state["retrieval_query"], "风险": state.get("risks", []),
            "检索词": state.get("search_terms", ""), "本轮条款": passages}


def render(result, chunks, payout):
    if result is None:
        return None, "empty_output"
    if not result.sufficient:
        return None, "model_insufficient"
    if not result.statements or not any(s.text.strip() for s in result.statements):
        return None, "empty_output"
    labels = {f"S{i}": chunk["source_id"] for i, chunk in enumerate(chunks, 1)}
    statements = []
    for item in result.statements:
        refs = [key.strip() for key in item.source_ids]
        if not refs or any(key not in labels for key in refs):
            return None, "validation_rejected"
        text = item.text.strip()
        # Only remove redundant labels already present in this statement's references.
        while match := re.search(r"(?:\[(S\d+)\]|【(S\d+)】)$", text):
            if (match[1] or match[2]) not in refs:
                return None, "validation_rejected"
            text = text[:match.start()].rstrip()
        if re.search(r"(?<![a-zA-Z0-9])S\d+(?![a-zA-Z0-9])", text):
            return None, "validation_rejected"
        statements.append(Statement(text=text, source_ids=[labels[key] for key in refs]))
    message = validated_answer(Answer(sufficient=True, statements=statements), chunks, payout)
    return message, "cited" if message else "validation_rejected"


async def generate(model, state: ClauseState, payout):
    payload = bind_sources(state)
    trace = list(state.get("answer_trace", []))
    reused = state["clause_status"] == "reused"
    question = HumanMessage(json.dumps(payload, ensure_ascii=False))
    for attempt in range(1 if reused else 2):
        tags = ["nostream", "e21_answer"]
        prompt = INSTRUCTIONS
        if attempt:
            tags.append("e21_repair")
            prompt += ("\n上次结构或引用未通过校验。请重新生成最简完整的结构化结果，"
                       "逐条核对短标签，正文只写事实。依据不足仍须返回 sufficient=false。")
        message = None
        if payload is None:
            status = "validation_rejected"
        else:
            try:
                result = await model.with_structured_output(Answer).ainvoke(
                    [SystemMessage(prompt), question], config={"tags": tags})
                message, status = render(result, state["evidence"], payout)
            except (OutputParserException, ValidationError, json.JSONDecodeError):
                status = "validation_rejected"
            except Exception as exc:
                get_logger(__name__).error("E2.1 条款回答生成失败", error_type=type(exc).__name__)
                status = "model_error"
        trace.append(dict(reused=reused, repair=bool(attempt), status=status,
                          binding_ok=payload is not None))
        if payload is None or status not in ("empty_output", "validation_rejected"):
            break

    if message:
        response = {"messages": [message]}
    elif status == "model_insufficient":
        response = reply(f"《{state['clause_name']}》本次查到的条款片段没有足够的直接依据，"
                         "无法确认所问内容。请提供对应的责任名称或条款章节以便进一步核对。")
    else:
        response = reply("暂时无法生成可核验的条款答复，请稍后重试或核对保单原文。")
    return {**response, "answer_trace": trace}, status


async def init_e21(checkpointer, *, enable_plans=False):
    return graph_e2.build_e2(checkpointer, generate=generate, outer=MemoryState, inner=ClauseState,
                             enable_plans=enable_plans)
