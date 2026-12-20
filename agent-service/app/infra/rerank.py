import httpx

from app.core.config import settings
from app.core.logging import get_logger


NATIVE_PATH = "/api/v1/services/rerank/text-rerank/text-rerank"


def native_rerank_url(base_url: str) -> str | None:
    url = base_url.strip().rstrip("/")
    if url.endswith(NATIVE_PATH):
        return url
    if url.endswith("/compatible-mode/v1"):
        return url.removesuffix("/compatible-mode/v1") + NATIVE_PATH
    return None


async def rerank_candidates(query, candidates, k):
    if not candidates:
        return []
    cfg = settings.rag
    if not cfg.reranker_api_key.strip():
        get_logger(__name__).warning("未配置 RERANKER_API_KEY，使用 RRF")
        return candidates[:k]
    endpoint = native_rerank_url(cfg.reranker_base_url)
    if not endpoint:
        raise ValueError("Unsupported native reranker endpoint")
    limit = min(k, len(candidates))
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.post(
                endpoint,
                headers={"Authorization": f"Bearer {cfg.reranker_api_key.strip()}"},
                json={
                    "model": cfg.reranker_model,
                    "input": {"query": query, "documents": [d.page_content for d in candidates]},
                    "parameters": {"top_n": limit, "return_documents": False},
                },
            )
            response.raise_for_status()
            indices = [item["index"] for item in response.json()["output"]["results"]]
            if (len(indices) != limit or len(set(indices)) != limit
                    or any(type(i) is not int or not 0 <= i < len(candidates) for i in indices)):
                raise ValueError("Invalid rerank indices")
            return [candidates[i] for i in indices]
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
        get_logger(__name__).warning("重排请求失败，使用 RRF", status=status)
        return candidates[:k]
