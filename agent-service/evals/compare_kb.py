"""Paired, read-only evidence benchmark for the pre/post migration indexes."""
import argparse
import asyncio
import json
import time
from pathlib import Path

import asyncpg
import httpx
from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_ollama import OllamaEmbeddings

from app.agents.workflows.clause_e11 import without_product
from app.core.config import settings
from app.infra.rerank import native_rerank_url
from app.rag.retriever import rrf_ranker
from evals.validate import validate

ROOT = Path(__file__).parent
INDEXES = {
    "old": ("insurance_collection_ollama", "parent_chunks_backup_20261220", 948),
    "new": ("insurance_ollama_v2", "parent_chunks", 240),
}


def questions():
    products = json.loads((ROOT/"datasets/products_v1.json").read_text("utf8"))
    for line in (ROOT/"datasets/insurance_v1.jsonl").read_text("utf8").splitlines():
        case = json.loads(line)
        for i, turn in enumerate(case["turns"], 1):
            expected = turn["expected"]
            if "evidence" not in expected:
                continue
            pid = expected["product_id"]
            query = without_product(turn["user"], products[str(pid)]["name"]) or "保险责任"
            yield dict(case=case["id"], turn=i, group=case["category"], product=pid,
                       question=turn["user"], query=query, **expected["evidence"])


async def rank(client, query, docs):
    # Mirror app.infra.rerank but reject a failed response instead of silently using RRF.
    cfg = settings.rag
    url = native_rerank_url(cfg.reranker_base_url)
    if not url or not cfg.reranker_api_key:
        raise RuntimeError("Missing native reranker")
    for attempt in range(4):
        try:
            response = await client.post(url, headers={"Authorization": "Bearer "+cfg.reranker_api_key.strip()},
                json={"model": cfg.reranker_model, "input": {"query": query,
                      "documents": [d.page_content for d in docs]}, "parameters": {"top_n": 5, "return_documents": False}})
            response.raise_for_status()
            indices = [v["index"] for v in response.json()["output"]["results"]]
            if len(set(indices)) != 5 or len(indices) != 5 or not set(indices) <= set(range(len(docs))):
                raise ValueError("Invalid ranks")
            return indices
        except httpx.HTTPError:
            if attempt == 3:
                raise
            await asyncio.sleep(2**attempt)


def score(question, parents, docs, order):
    quote = "".join(question["quote"].split())
    seen, items = set(), []
    for i in order:
        key = docs[i].metadata["parent_id"]
        if key in seen:
            continue
        seen.add(key)
        p = parents[key]
        if p["product_id"] != question["product"] or p["clause_name"] != question["pdf"]:
            raise ValueError("Wrong product or PDF")
        text = "".join(p["content"].split())
        section = " / ".join(p["section_path"])
        items.append(dict(id=key, section=section, length=len(text), hit=quote in text,
                          end=text.find(quote)+len(quote) if quote in text else None))
    return items


async def main(raw=False):
    validate(True)
    cases = list(questions())
    if raw:
        for case in cases:
            case["query"] = case["question"]
    output = ROOT/"results"/f"kb_pair_{int(time.time())}"
    output.mkdir(parents=True)
    print(output, flush=True)
    db = await asyncpg.connect(settings.db.get_checkpointer_url)
    stores, parents = {}, {}
    embedding = OllamaEmbeddings(model="qwen3-embedding:0.6b", dimensions=1024)
    for name, (collection, table, size) in INDEXES.items():
        rows = await db.fetch(f"SELECT id, product_id, clause_name, section_path, content FROM {table}")
        parents[name] = {str(r["id"]): r for r in rows}
        store = Milvus(embedding_function=embedding, collection_name=collection,
                       builtin_function=BM25BuiltInFunction(analyzer_params={"type":"chinese"}),
                       vector_field=["dense","sparse"], connection_args={"uri":settings.rag.milvus_url},
                       auto_id=True)
        vectors = store.client.query(collection, filter="product_id >= 0", limit=size+1,
                                     output_fields=["parent_id","product_id"])
        if len(vectors) != size or len(rows) != size or {
            (v["parent_id"],v["product_id"]) for v in vectors
        } != {(str(r["id"]),r["product_id"]) for r in rows}:
            raise ValueError("Index and table do not match")
        stores[name] = store
        print(name, size, flush=True)
    await db.close()
    limit = asyncio.Semaphore(4)
    async with httpx.AsyncClient(timeout=25) as client:
        async def run(q):
            async with limit:
                for name, store in stores.items():
                    pid = q["product"]
                    docs = await store.asimilarity_search(q["query"], 10, fetch_k=10,
                        expr=f"product_id == {pid}", reranker=rrf_ranker())
                    if len(docs) != 10:
                        raise ValueError((q["case"],name,len(docs)))
                    indices = await rank(client, q["query"], docs)
                    corpus = parents[name]
                    q[name] = dict(available=any(
                        p["product_id"] == pid and p["clause_name"] == q["pdf"] and
                        "".join(q["quote"].split()) in "".join(p["content"].split()) for p in corpus.values()),
                        rrf=score(q,corpus,docs,range(10)), top=score(q,corpus,docs,indices))
                with (output/"pairs.jsonl").open("a",encoding="utf8") as f:
                    f.write(json.dumps(q,ensure_ascii=False)+"\n")
                print(q["case"],q["turn"],*[next((i for i,v in enumerate(q[k]["top"],1) if v["hit"]),0)
                      for k in INDEXES],flush=True)
        await asyncio.gather(*(run(q) for q in cases))
    print("complete", len(cases), settings.rag.reranker_model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true", help="Keep the original question including product name")
    asyncio.run(main(parser.parse_args().raw))
