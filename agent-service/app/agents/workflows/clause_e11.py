"""Fresh clause search. The original question stays separate from model-generated terms."""
import re

from app.agents.evidence import is_payout, facets
from app.core.logging import get_logger
from app.modules.product.resolver import ALIASES, normalize
from .clause_e1 import ClauseState, fetch_current_clause


class SearchState(ClauseState, total=False):
    search_terms: str
    search_stats: dict | None


def without_product(text: str, name: str) -> str:
    labels = sorted({normalize(label) for label in (name, *ALIASES.get(name, ()))},
                    key=len, reverse=True)
    pattern = "|".join(map(re.escape, labels))
    return " ".join(part for word in text.split()
                    if (part := re.sub(pattern, "", normalize(word)).strip("的，。？！,?!")))


def usable_chunks(chunks: list[dict], topic: str, payout=False) -> list[dict]:
    """Reject catalog/outline hits and unrelated passages. This is a lexical signal only."""
    terms = {pair for pair in re.findall(r"(?=([\u4e00-\u9fff]{2}))", topic)
             if pair not in {"条款", "正文", "保险", "产品", "什么", "怎么", "如何", "需要", "是否", "哪些"}}
    valid = []
    for chunk in chunks:
        path, body = " ".join(chunk["section_path"]), chunk["content"]
        body = body.strip()
        if not body or re.search(r"(适用产品|目录|章节标题|索引)['\"\]\s]*$", path):
            continue
        if re.match(r"(?:适用产品(?:\s|[:：]|$)|\|?\s*目录字段|目录\s*$)", body):
            continue
        if normalize(body) in normalize(path) or re.fullmatch(r"第.{1,5}[章节条][^。，；：]*", body):
            continue
        # The product title in the path can match a topic even on unrelated pages.
        section = re.sub(r"^.*?(?=第\s*\d+\s*[章节条])", "", path)
        if terms and not (payout and facets(chunk)) and not any(term in body or term in section for term in terms):
            continue
        valid.append(chunk)
    if payout:
        subject = re.sub(r"是否|能否|能不能|可以|会不会|赔付|获赔|理赔|赔吗|报销|保险|条款|如果|请问|怎么|如何", " ", topic)
        keywords = set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", subject))
        if keywords and not any(word in chunk["content"] or word in " ".join(chunk["section_path"])
                                for chunk in valid for word in keywords):
            return []
    return valid


async def search(state: SearchState):
    name = state["clause_name"]
    original = without_product(state["retrieval_query"], name)
    rewrite = without_product(state.get("search_terms", ""), name)
    first = rewrite or original or "保险责任"
    second = " ".join(dict.fromkeys((original + " " + first + " 条款正文").split()))
    stats = {"rewritten": bool(rewrite), "valid_counts": []}
    payout = is_payout(state["retrieval_query"])
    nonempty = False
    for query, k, tag in ((first, 5, "e1_forced"), (second, 10, "e11_retry")):
        try:
            result = await fetch_current_clause.ainvoke(
                {"query": query, "product_id": state["clause_product_id"], "k": k,
                 "document_id": state["document_id"], "payout": payout},
                config={"tags": [tag]},
            )
        except Exception as exc:
            get_logger(__name__).error("E1.1 条款检索失败", error_type=type(exc).__name__)
            return dict(clause_status="retrieval_error", evidence=[], search_stats=stats)
        chunks = result["chunks"]
        nonempty |= bool(chunks)
        evidence = usable_chunks(chunks, first if tag == "e1_forced" else first + " " + original, payout)
        stats["valid_counts"].append(len(evidence))
        if evidence:
            stats["used_indices"] = [chunks.index(chunk) for chunk in evidence]
            return dict(clause_status="retrieved", evidence=evidence, search_stats=stats)
    return dict(clause_status="insufficient" if nonempty else "empty", evidence=[], search_stats=stats)
