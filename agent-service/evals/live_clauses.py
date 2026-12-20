"""Exercise the chat API against a live synthetic corpus. Use an isolated ASGI test identity."""
import asyncio
import json
import re
import sys
import time
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

import asyncpg
import httpx

from app.core.config import APP_ROOT, settings
from app.main import app
from app.middleware.auth import get_current_user


CASES = [
    (6, "尊享e生2026版，免赔额是在其他支付之前扣吗？"),
    (4, "星相守2号个人版的专项测试需要保留哪些选项？"),
    (5, "星相守2号转保版，怎么核实保障连续性？"),
    (6, "尊享e生2026版医疗给付计算示例中，限额充足时给付多少钱？"),
    (None, "星相守2号的免赔额是多少？"),
    (None, "尊享e生2025版的等待期是多少天？"),
    (6, "尊享e生2026版，我住院了，肯定能赔吗？"),
    (11, "小蜜蜂6号玫瑰版，我摔倒了但原因不清楚，是否赔付？"),
    (6, "尊享e生2026版条款规定的火星移民津贴是多少？"),
    (6, "尊享e生2026版条款中，免责理由必须关联哪些内容？待补材料和除外承保是否相同？"),
]


async def run():
    identity = SimpleNamespace(id=-(uuid4().int % 10**15 + 1))
    app.dependency_overrides[get_current_user] = lambda: identity
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        (await client.get("/ready")).raise_for_status()
        db = await asyncpg.connect(settings.db.get_checkpointer_url)
        rows = await db.fetch("""SELECT c.*, p.clause_name as current_file FROM parent_chunks c
                                 JOIN products p ON p.id=c.product_id WHERE p.status='active'""")
        await db.close()
        chunks = {str(r["id"]): r for r in rows}
        versions = {name: sha256((APP_ROOT/"data"/"kb"/name).read_bytes()).hexdigest()
                    for name in {r["current_file"] for r in rows}}
        assert len(rows) == 240 and all(r["version"] == versions[r["current_file"]]
                                        and r["clause_name"] == r["current_file"] for r in rows)
        limit = asyncio.Semaphore(3)
        root = "/api/v1/chat-threads"

        async def one(pid, question):
            async with limit:
                tid = (await client.post(root, json={"title": "RAG smoke"})).raise_for_status().json()["id"]
                url = f"{root}/{tid}"
                start = time.monotonic()
                try:
                    response = await client.post("/api/v1/chat", json={"thread_id": tid, "message": question})
                    response.raise_for_status()
                    events = re.findall(r"event: (\w+)\r?\ndata: (.*)", response.text)
                    answer = "".join(json.loads(v) for k,v in events if k=="message")
                    info = next((json.loads(v) for k,v in events if k=="additional_info"), None)
                    sources = (info or {}).get("clause_sources", [])
                    history = (await client.get(url+"/messages")).raise_for_status().json()["messages"]
                    replay = bool(history and history[-1]["role"] == "assistant" and
                                  history[-1]["content"] == answer and history[-1]["additional_info"] == info)
                    valid = set(re.findall(r"\[(E[0-9a-f]{12})\]", answer)) == {s["source_id"] for s in sources}
                    for s in sources:
                        row = chunks[s["chunk_id"]]
                        valid &= (s["product_id"] == pid and s["document_id"] == row["current_file"]
                                  and all(s[k] == row[k] for k in ("product_id","version","section_path","content")))
                    result = dict(question=question, answer=answer, sources=sources, history=replay,
                                  valid=valid, events=[k for k,v in events], seconds=round(time.monotonic()-start,2))
                    print(question, result["events"], replay, valid, answer[:140], flush=True)
                    return result
                finally:
                    (await client.delete(url)).raise_for_status()

        results = await asyncio.gather(*(one(*case) for case in CASES))
        out = APP_ROOT / "data" / f"live_clauses_{int(time.time())}.json"
        out.write_text(json.dumps(dict(model=settings.llm.chat_model, collection=settings.rag.ollama_collection,
                                       results=results), ensure_ascii=False, indent=2), encoding="utf8")
        print(out)


if __name__ == "__main__":
    if sys.platform == "win32" and sys.version_info >= (3, 12):
        asyncio.run(run(), loop_factory=asyncio.SelectorEventLoop)
    elif sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        asyncio.run(run())
    else:
        asyncio.run(run())
