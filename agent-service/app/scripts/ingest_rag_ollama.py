"""Build the RAG index using the local Ollama embedding model."""

import asyncio
from os import getenv

from langchain_milvus import BM25BuiltInFunction, Milvus
from langchain_ollama import OllamaEmbeddings

from app.core.config import settings
from app.core.logging import get_logger
from app.infra.database import AsyncSessionFactory, close_database
from app.modules.product.service import ProductService

logger = get_logger(__name__)
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
COLLECTION_NAME = settings.rag.ollama_collection


async def main() -> None:
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434",
    )
    vector = await embeddings.aembed_query("保险条款向量初始化检查")
    logger.info(f"Ollama 模型 {EMBEDDING_MODEL} 已就绪，向量维度 {len(vector)}")

    from app.rag.pipeline import RagPipeline

    vector_store = None
    pipeline = None
    try:
        async with AsyncSessionFactory() as session:
            products = await ProductService(session).list_products()
        if not products:
            logger.info("没有需要导入的在售保险产品")
            return

        vector_store = Milvus(
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME,
            builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
            vector_field=["dense", "sparse"],
            connection_args={"uri": settings.rag.milvus_url},
            auto_id=True,
        )

        pipeline = RagPipeline(vector_store)

        logger.info(f"向 {COLLECTION_NAME} 导入 {len(products)} 个产品")
        for product in products:
            logger.info(f"正在导入：{product.name}")
            await pipeline.ingest(product)
        logger.info("Ollama 知识库构建完毕")
    finally:
        try:
            if pipeline is not None:
                pipeline.close()
            elif vector_store is not None:
                vector_store.client.close()
        finally:
            await close_database()


if __name__ == "__main__":
    asyncio.run(main())
