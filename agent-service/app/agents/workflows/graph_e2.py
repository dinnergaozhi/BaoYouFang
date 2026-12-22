"""E2: thread-local evidence reuse with the E1.2.1 router, retriever and answer model."""
import asyncio

from langchain.chat_models import init_chat_model

from app.agents import evidence
from app.agents.memory import evidence as memory
from app.core.config import settings
from . import clause_e1, clause_e11, graph_e11, graph_e121, router_e121
from .graph_e1 import build_graph


class MemoryState(graph_e121.E121State, total=False):
    draft: dict | None
    previous_product_id: int | None
    evidence_turn: int
    evidence_memory: list[memory.EvidenceRecord]
    reuse_reason: str | None
    reuse_source_turn: int | None
    reuse_fallback: str | None


class ClauseState(graph_e121.ClauseState, total=False):
    previous_product_id: int | None
    evidence_turn: int
    evidence_memory: list[memory.EvidenceRecord]
    reuse_reason: str | None
    reuse_source_turn: int | None
    reuse_fallback: str | None


def topic(state):
    return clause_e11.without_product(state.get("search_terms", ""), state["clause_name"])


async def check_memory(state: ClauseState):
    pid = state["clause_product_id"]
    document = state["document_id"]
    question = state["retrieval_query"]
    record = next((r for r in state["evidence_memory"] if r["product_id"] == pid), None)

    def miss(reason):
        return {"reuse_reason": reason, "evidence": []}

    if not record:
        return miss("no_history")
    if state.get("risks") or evidence.is_payout(question):
        return miss("risk_or_payout")
    if memory.REFRESH.search(question):
        return miss("refresh_requested")
    changed = state.get("previous_product_id") not in (None, pid)
    if (state.get("product_relation") == "switch_product" or changed) and not (
            memory.RETURN.search(question) or state.get("product_relation") == "refer_previous"):
        return miss("product_switch")
    if not topic(state):
        return miss("no_topic")
    if record["document_id"] != document or not document:
        return miss("document_changed")
    try:
        version = await asyncio.to_thread(evidence.document_version, document)
    except OSError:
        return miss("version_unavailable")
    if not memory.valid(record, pid, document, version):
        return miss("invalid_source")
    query = clause_e11.without_product(question, state["clause_name"])
    chosen = memory.select(record, query, topic(state))
    if not chosen:
        return miss("insufficient_overlap")
    return dict(clause_status="reused", evidence=chosen, reuse_reason="matched",
                reuse_source_turn=record["turn"])


async def search(state: ClauseState):
    result = await clause_e11.search(state)
    pid = state["clause_product_id"]
    # Invalidate the old group even if a forced refresh fails. Never combine
    # chunks from different turns under one source turn.
    records = [r for r in state["evidence_memory"] if r["product_id"] != pid]
    chunks = result["evidence"][:memory.MAX_CHUNKS]
    if chunks and topic(state) and not state.get("risks") and not evidence.is_payout(state["retrieval_query"]):
        document = state["document_id"]
        version = chunks[0]["version"]
        record = memory.EvidenceRecord(product_id=pid, document_id=document, version=version,
                                       turn=state["evidence_turn"], topic=topic(state), chunks=chunks)
        if memory.valid(record, pid, document, version):
            records.append(record)
    return {**result, "evidence_memory": records[-memory.MAX_PRODUCTS:]}


async def init_e2(checkpointer, *, enable_plans=False):
    return build_e2(checkpointer, enable_plans=enable_plans)


def build_e2(checkpointer, *, generate=None, outer=MemoryState, inner=ClauseState, enable_plans=False):
    model = init_chat_model(settings.llm.chat_model, api_key=settings.llm.api_key,
                            extra_body={"thinking": {"type": "disabled"}})
    classify = router_e121.make_router(model)

    async def route(state):
        decision = await classify(state)
        turn = state.get("evidence_turn", 0) + 1
        records = [r for r in state.get("evidence_memory", [])
                   if 0 < turn - r["turn"] <= memory.MAX_AGE]
        selected = state.get("product_memory", {}).get("selected") or {}
        return {**decision, **({"answer_trace": []} if generate is not None else {}),
                "previous_product_id": selected.get("id"),
                "evidence_turn": turn, "evidence_memory": records,
                "reuse_reason": None, "reuse_source_turn": None, "reuse_fallback": None}

    clauses = clause_e1.clause_graph(model, state_schema=inner, search=search, generate=generate,
                                     resolve=graph_e121.resolve, trace_answer=True,
                                     check_memory=check_memory)
    return build_graph(checkpointer, model, route, outer, graph_e11.DisplayMemory(), clauses,
                       enable_plans=enable_plans)
