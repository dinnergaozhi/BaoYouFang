from langchain_milvus import Milvus
from pymilvus import Function, FunctionType
from sqlalchemy.ext.asyncio import AsyncSession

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
        child_chunks = await self.vector_store.asimilarity_search(
            query,
            k,
            fetch_k=10,
            expr=f"product_id == {product_id}",
            reranker=create_cross_encoder_ranker([query])
        )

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











