from langchain_milvus import Milvus, BM25BuiltInFunction
from langchain_openai import OpenAIEmbeddings

from app.core.config import settings
from app.rag.pipeline import RagPipeline
from app.rag.repository import ParentChunkRepository
from app.rag.retriever import ParentChunkRetriever
from langchain_ollama import OllamaEmbeddings

#初始化 vector_store
# embeddings = OpenAIEmbeddings(
#     model=settings.rag.embedding_model,
#     base_url=settings.rag.embedding_base_url,
#     api_key=settings.rag.embedding_api_key,
#     check_embedding_ctx_length=False
# )
embeddings=OllamaEmbeddings(
    model="qwen3-embedding:0.6b",
    dimensions=1024,
)

vector_store = Milvus(
    embedding_function=embeddings,
    collection_name=settings.rag.ollama_collection,
    builtin_function=BM25BuiltInFunction(analyzer_params={"type":"chinese"}),
    vector_field=["dense", "sparse"],
    connection_args={"uri":settings.rag.milvus_url},
    auto_id=True,
)

# 初始化pipeline

rag_pipeline = RagPipeline(vector_store)

# 创建 retriever
retriever = ParentChunkRetriever(vector_store)


def close_rag():
    rag_pipeline.close()
    vector_store.client.close()
