"""E1.2.1 validates router fields locally so a bad hint need not discard a safe decision."""
import asyncio
import json

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.agents.intent_router import match_social_intent, response_by_social_intent
from app.core.logging import get_logger
from . import graph_e12, router_d2

Decision = graph_e12.Decision
HINTS = {"product_relation": "unclear", "search_terms": ""}
PROMPT = graph_e12.PROMPT + """
仅返回规定字段。换到付款条款、改问等待期等只换主题时沿用当前产品。
risks 必须为数组，两个判断字段使用布尔值。无检索词填空串，产品关系不明填 unclear。"""


def issues(exc):
    """Do not log inputs, validation messages or model-supplied field names."""
    if not isinstance(exc, ValidationError):
        return [{"field": "response", "code": type(exc).__name__}]
    result = []
    for err in exc.errors(include_input=False, include_context=False, include_url=False):
        field = err["loc"][0] if err["loc"] else "response"
        result.append({"field": field if field in Decision.model_fields else "response",
                       "code": err["type"]})
    return result


def validate(output):
    try:
        return Decision.model_validate(output, strict=True), []
    except ValidationError as exc:
        errors = issues(exc)
        if not isinstance(output, dict) or any(e["field"] not in HINTS for e in errors):
            raise
        repaired = dict(output)
        for err in errors:
            repaired[err["field"]] = HINTS[err["field"]]
        return Decision.model_validate(repaired, strict=True), errors


def make_router(model):
    # A JSON schema yields tool arguments without eager Pydantic validation.
    classifier = model.with_structured_output(Decision.model_json_schema())

    async def route(state):
        query = state["messages"][-1].text
        trace = dict(attempts=0, errors=[], recovery=None)
        update = dict(previous_workflow=state.get("active_workflow"), route_error=None,
                      route_trace=trace, raw_intent=None, predicted_intent=None, social_reply=None,
                      raw_risks=[], risks=[], chitchat_count=0, product_relation=None,
                      resolution_source=None, search_terms="", search_stats=None, answer_status=None)
        social = match_social_intent(query)
        if social:
            return {**update, "route_source": "social", "predicted_intent": "chitchat",
                    "active_workflow": "social", "social_reply": response_by_social_intent(social)}
        info = graph_e12.context(state, query)
        prompt = PROMPT
        for attempt in (1, 2):
            trace["attempts"] = attempt
            try:
                async with asyncio.timeout(20):
                    output = await classifier.ainvoke(
                        [SystemMessage(prompt), HumanMessage(json.dumps(info, ensure_ascii=False))],
                        config={"tags": ["nostream", "d2_router"] + (["route_retry"] if attempt == 2 else [])},
                    )
                decision, repairs = validate(output)
            except Exception as exc:
                errors = issues(exc)
                kind = type(exc).__name__
                trace["errors"].append(dict(attempt=attempt, kind=kind, issues=errors))
                retry = attempt == 1 and isinstance(exc, (ValidationError, OutputParserException, json.JSONDecodeError))
                get_logger(__name__).warning("E1.2.1 路由异常", attempt=attempt, kind=kind,
                                             issues=errors, retry=retry)
                if retry:
                    fields = sorted({err["field"] for err in errors})
                    prompt += "\n上次响应未通过校验，请重新分类并严格遵循字段类型与枚举。检查 " + "、".join(fields)
                    continue
                return {**update, "active_workflow": "router_error", "route_source": "error",
                        "route_error": kind}
            if repairs:
                trace["errors"].append(dict(attempt=attempt, kind="ValidationError", issues=repairs))
                get_logger(__name__).warning("E1.2.1 路由辅助字段降级", attempt=attempt, issues=repairs)
                trace["recovery"] = "local" if attempt == 1 else "retry_and_local"
            elif attempt == 2:
                trace["recovery"] = "retry"
            break

        intent, risks = router_d2.resolve(decision, info)
        node = "advisor" if intent in ("recommendation", "clause_query", "knowledge", "clarify") else intent
        if intent == "clause_query":
            update["product_relation"] = decision.product_relation
            update["search_terms"] = " ".join(decision.search_terms.split())[:120]
        return {**update, "predicted_intent": intent, "raw_intent": decision.intent,
                "risks": risks, "raw_risks": decision.risks, "active_workflow": node,
                "route_source": "model",
                "chitchat_count": state.get("chitchat_count", 0) if node == "chitchat" else 0}

    return route
