from langchain_milvus import Milvus
from pymilvus import Function, FunctionType
from pymilvus.exceptions import MilvusException
from app.core.logging import get_logger
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.rerank import native_rerank_url, rerank_candidates
from app.core.config import settings
from app.infra.database import AsyncSessionFactory
from .repository import ParentChunkRepository


def create_cross_encoder_ranker(queries: list[str]):
    return Function(
        name="dashscope_semantic_ranker",
        input_field_names=["text"],
        function_type=FunctionType.RERANK,
        params={
            "reranker":"model",
            "provider": "ali",
            "endpoint": settings.rag.reranker_endpoint,
            "model_name": settings.rag.reranker_model,
            "queries": queries,
            "max_client_batch_size": 5,
        }
    )


def rrf_ranker():
    return Function(
        name="rrf", input_field_names=[], function_type=FunctionType.RERANK,
        params={"reranker": "rrf", "k": 60},
    )


class ParentChunkRetriever:
    def __init__(
            self,
            vector_store: Milvus,
    ):
        self.vector_store = vector_store

    async def retrieve(
            self,
            query: str,
            k : int,
            product_id: int,
    ):
        async def search(ranker, count=k):
            return await self.vector_store.asimilarity_search(
                query, count, fetch_k=max(10, count), expr=f"product_id == {product_id}", reranker=ranker
            )

        if native_rerank_url(settings.rag.reranker_base_url):
            candidates = await search(rrf_ranker(), max(10, k))
            child_chunks = await rerank_candidates(query, candidates, k)
        else:
            try:
                child_chunks = await search(create_cross_encoder_ranker([query]))
            except MilvusException as exc:
                if "401 Unauthorized" not in str(exc) or "InvalidApiKey" not in str(exc):
                    raise
                get_logger(__name__).warning("重排服务鉴权失败，本次检索改用 Milvus RRF")
                child_chunks = await search(rrf_ranker())

        parent_ids = dict.fromkeys([
            child_chunk.metadata.get("parent_id")
            for child_chunk in child_chunks
        ])

        if not parent_ids:
            return []

        async with AsyncSessionFactory() as session:
            repo = ParentChunkRepository(session)
            parents = await repo.query_by_ids(parent_ids)

        parent_id_dict = {
            str(parent.id): parent
            for parent in parents
        }

        parent_chunks = [
            parent_id_dict.get(id)
            for id in parent_ids
        ]

        return parent_chunks
