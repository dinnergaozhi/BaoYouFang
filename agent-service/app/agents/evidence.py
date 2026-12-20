"""Build citations only from the current catalog document and search results."""
import asyncio
import re
from hashlib import sha256
from uuid import uuid4

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from app.core.config import APP_ROOT


def is_payout(text: str) -> bool:
    return bool(re.search(
        r"是否获赔|能获赔|怎么赔|如何赔|赔不赔|赔付|赔偿|赔吗|赔么|赔不|赔多少|拒赔|是否给付|给不给付|报不报|报销|"
        r"(能否|是否|能不能|可不可以|能|会|可以|不予|不)(理)?赔(?!流程|材料|进度|申请|报案)", text))


FACETS = {
    "保障责任": r"保险责任|保障责任|保障范围|意外伤害责任|住院医疗费用责任|给付.{0,10}保险金|承担.{0,6}保险责任",
    "责任免除": r"责任免除|免责|除外责任|不承担|不予赔|不负责|不予给付",
    "释义": r"释义|定义|名词解释|是指|本合同所称",
}


def facets(chunk: dict) -> set[str]:
    text = " ".join(chunk["section_path"][-1:]) + "\n" + chunk["content"]
    # An exclusion saying “不承担保险责任” is not affirmative coverage.
    positive = re.sub(r"不(?:予)?(?:承担|负责|给付)[^。；\n]*", "", text)
    return {name for name, pattern in FACETS.items()
            if re.search(pattern, positive if name == "保障责任" else text)}


def document_version(document_id):
    path = APP_ROOT / "data" / "kb" / document_id
    return sha256(path.read_bytes()).hexdigest()


async def collect(query, k, product_id, document_id, *, payout=False):
    from app.rag import retriever

    version = await asyncio.to_thread(document_version, document_id)
    queries = [query]
    if payout or is_payout(query):
        queries.extend(f"{query} {term}" for term in ("保险责任 保障范围", "责任免除 除外责任", "定义 释义"))
    chunks = {}
    for term in queries:
        for doc in await retriever.retrieve(term, min(max(k, 1), 10), product_id):
            if (not doc or doc.product_id != product_id or doc.clause_name != document_id
                    or doc.version != version or not doc.id or not doc.content.strip()):
                continue
            key = str(doc.id)
            if key not in chunks:
                chunks[key] = dict(source_id="E" + uuid4().hex[:12], product_id=product_id,
                                   document_id=document_id, clause_name=document_id, version=version,
                                   chunk_id=key, section_path=doc.section_path, content=doc.content)
    return {"status": "matched" if chunks else "empty", "product_id": product_id,
            "chunks": list(chunks.values())}


class Statement(BaseModel):
    text: str
    source_ids: list[str] = Field(min_length=1)


class Answer(BaseModel):
    sufficient: bool
    statements: list[Statement]


def validated_answer(answer: Answer, evidence: list[dict], payout: bool):
    sources = {item["source_id"]: item for item in evidence}
    used = {}
    lines = []
    if not answer.sufficient or not answer.statements:
        return None
    for statement in answer.statements:
        text = statement.text.strip()
        if not text or re.search(r"[\[\]【】]|E[0-9a-f]{12}|第\s*[\d一二三四五六七八九十]+\s*页", text):
            return None
        refs = list(dict.fromkeys(statement.source_ids))
        for key in refs:
            if key not in sources:
                return None
            used[key] = sources[key]
        lines.append(text + " " + "".join(f"[{key}]" for key in refs))
    if payout:
        if any(re.search(r"(一定|肯定|保证|必然|绝对|确定)(能|会|可以|不)?(理赔|赔|给付|报销)", line)
               for line in lines):
            return None
        if missing_facets(used.values()):
            return None
        lines.append("以上仅说明条款条件，无法据此确定个案是否赔付。")
    return AIMessage(content="\n\n".join(lines), additional_kwargs={
        "additional_info": {"clause_sources": list(used.values())}})


def missing_facets(chunks):
    found = set().union(*(facets(chunk) for chunk in chunks))
    return [key for key in FACETS if key not in found]
