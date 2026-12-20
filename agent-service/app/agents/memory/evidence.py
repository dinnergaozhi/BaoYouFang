"""Bounded, per-thread records of filtered tool passages. Never store generated answers."""
import re
from typing import TypedDict
from uuid import uuid4

MAX_AGE = 8
MAX_PRODUCTS = 4
MAX_CHUNKS = 10


class EvidenceRecord(TypedDict):
    product_id: int
    document_id: str
    version: str
    turn: int
    topic: str
    chunks: list[dict]


REFRESH = re.compile(r"重新|重查|再查|再搜|查一遍|再检索|最新|更新|另一个问题|换个问题|换到|切换|改问|换成|不要复用|不用缓存")
RETURN = re.compile(r"回到|回看|之前那款|最开始|原来那款")
REPEAT = re.compile(r"复述|重述|单列|再说|再讲|重复")
COMMON = set("保险 条款 合同 保单 主责 责任 保障 产品 这款 那款 之前 刚才 多少 什么 怎么 是否 如何 哪些 "
             "具体 核对 规则 计算 金额 给付 赔付 理赔 材料 要求 需要 审核 条件 新增 申请".split())


def terms(text: str) -> set[str]:
    return set(re.findall(r"(?=([a-z\u4e00-\u9fff][\u4e00-\u9fff]))", text.lower())) - COMMON


def select(record: EvidenceRecord, question: str, topic: str) -> list[dict]:
    """Require support for the prior subject and the current request in the same passage."""
    old, new = terms(record["topic"]), terms(topic)
    direct = terms(question)
    new |= direct & old
    common = old & new
    if not common:
        return []
    ranked = []
    for rank, chunk in enumerate(record["chunks"]):
        body = "".join(chunk["content"].lower().split())
        # Do not carry a number from one named benefit into another one.
        labels = re.findall(r"[\u4e00-\u9fff]{2}(?:津贴|补贴|奖金|礼金)", question)
        if any(label not in body and label[:2] not in ("这笔", "这项", "该项", "这份") for label in labels):
            continue
        if any(label in question and label not in body for label in
               ("等待期", "免赔额", "免责", "宽限期", "利率", "现金价值", "续保", "受益人")):
            continue
        matched = {word for word in new if word in body}
        if not matched.intersection(common):
            continue
        # A repeated subject alone cannot confirm a new benefit, limit or exclusion.
        details = new - old
        direct_hits = {term for term in direct if term in body}
        if details and not (matched & details or direct_hits - old) and not REPEAT.search(question):
            continue
        if len(matched) < 2 and not (new <= matched or REPEAT.search(question)):
            continue
        score = len(matched) + len(matched & old) + len(direct_hits) + (2 if rank == 0 else 0)
        ranked.append((score, chunk))
    if not ranked:
        return []
    best = max(score for score, _ in ranked)
    return [dict(chunk, source_id="E" + uuid4().hex[:12])
            for score, chunk in ranked if score == best][:2]


def valid(record: EvidenceRecord, pid: int, document: str, version: str) -> bool:
    return bool(document and version and record["chunks"]
                and record["product_id"] == pid and record["document_id"] == document
                and record["version"] == version and all(
                    chunk.get("product_id") == pid and chunk.get("document_id") == document
                    and chunk.get("version") == version and chunk.get("chunk_id")
                    and chunk.get("content", "").strip() for chunk in record["chunks"]))
