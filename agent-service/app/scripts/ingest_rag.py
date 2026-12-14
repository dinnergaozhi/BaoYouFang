import asyncio

from langchain_milvus import Milvus, BM25BuiltInFunction
from langchain_openai import OpenAIEmbeddings

from app.core.config import settings
from app.core.logging import get_logger
from app.infra.database import AsyncSessionFactory, close_database
from app.modules.product.service import ProductService
from app.rag.pipeline import RagPipeline

logger = get_logger(__name__)

async def main() -> None:
    embeddings = OpenAIEmbeddings(
        model=settings.rag.embedding_model,
        base_url=settings.rag.embedding_base_url,
        api_key=settings.rag.embedding_api_key,
        check_embedding_ctx_length=False
    )

    vector_store = Milvus(
        embedding_function=embeddings,
        collection_name="insurance_collection",
        builtin_function=BM25BuiltInFunction(analyzer_params={"type":"chinese"}),
        vector_field=["dense", "sparse"],
        connection_args={"uri":settings.rag.milvus_url},
        auto_id=True,
    )

    pipeline = RagPipeline(vector_store)

    try:
        async with AsyncSessionFactory() as session:
            service = ProductService(session)
            products = await service.list_products()
        logger.info(f"查询到{len(products)}个产品")

        for product in products:
            logger.info(f"正在构建知识库：{product.name}")
            await pipeline.ingest(product)
            logger.info(f"完成：{product.name}")

        logger.info("RAG知识库构建完毕")
    finally:
        # Milvus 内部持有同步/异步两个客户端，RagPipeline 本身无状态，无需 close()
        vector_store.client.close()
        pipeline.close()
        if vector_store._async_milvus_client is not None:
            await vector_store._async_milvus_client.close()
        await close_database()

if __name__ == "__main__":
    asyncio.run(main())