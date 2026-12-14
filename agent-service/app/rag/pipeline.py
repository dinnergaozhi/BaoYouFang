from typing import Any
from uuid import uuid4

from langchain.chat_models import init_chat_model

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_milvus import Milvus
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from openai.types import vector_store

from app.core.config import settings, APP_ROOT
from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.rag.mineru_client import RetryingMinerU
from app.rag.models import ParentChunk
from app.rag.repository import ParentChunkRepository

MARKDOWN_OPTIMIZATION_PROMPT = """
下面这份Markdown文档是从保险条款PDF解析得来，由于PDF中各个小节是表格形式存在，所以解析时出现所乱。
分析内容，帮我转为格式化Markdown文本
- 标题等级要从1级标题开始，逐层增加，目录和文档名不计入标题等级
- 输出结果中不要包含正文开始之前的部分
- 输出结果只包含Markdown正文，不要解释或代码围栏
- 不要修改保险条款
""".strip()

class RagPipeline:

    def __init__(self, vector_store: Milvus):
        self._mineru = RetryingMinerU(
            settings.rag.mineru_token
        )

        self._llm = init_chat_model(
            settings.llm.chat_model,
            api_key=settings.llm.api_key,
            extra_body={
                "thinking": {
                    "type":"disabled",
                }
            },
            max_tokens=10000,
        )

        self._markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ('#', 'h1'),
                ('##', 'h2'),
                ('###', 'h3'),
                ('####', 'h4'),
            ],
            strip_headers=True,
        )

        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "；", ";", "，", ","],
            keep_separator="end",
        )

        self._vector_store = vector_store


    async def ingest(
            self,
            product: Product
    ):
        # 加载解析文档
        file_path = APP_ROOT / 'data' / 'kb' / product.clause_name
        markdown = self._parse_document(str(file_path))
        # 切分文档
        parent_chunks, child_chunks = self._split_documents(markdown, product)
        # 存入向量库
        self._save_child_chunks(child_chunks, product)
        # 存入数据库
        await self._save_parent_chunks(parent_chunks=parent_chunks, product=product)

    async def _save_parent_chunks(
            self,
            parent_chunks: list[ParentChunk],
            product: Product
    ):
        async with AsyncSessionFactory() as session:
            async with session.begin():
                repo = ParentChunkRepository(session)
                await repo.delete_by_product(product.id)
                repo.add_all(parent_chunks)

    def _save_child_chunks(self, child_chunks: list[Document], product: Product):
        if self._vector_store.client.has_collection(self._vector_store.collection_name):
            deleted = self._vector_store.delete(expr=f"product_id == {product.id}")
            if not deleted:
                raise RuntimeError(f"删除产品 {product.id} 的旧向量失败")
        self._vector_store.add_documents(child_chunks)

    def _parse_document(
            self,
            file_path
    ):
        result = self._mineru.extract(str(file_path))
        response = self._llm.invoke([
            SystemMessage(MARKDOWN_OPTIMIZATION_PROMPT),
            HumanMessage(result.markdown)
        ])
        return response.content


    def _split_documents(
            self,
            markdown: str | list[str | dict[Any, Any]],
            product: Product
    ):
        sections = self._markdown_splitter.split_text(markdown)
        # 处理父子块
        parent_chunks: list[ParentChunk] = []
        child_chunks: list[Document] = []

        for section in sections:
            section_path = list(section.metadata.values())
            parent = ParentChunk(
                id=uuid4(),
                product_id=product.id,
                content=section.page_content,
                section_path=section_path,
                clause_name=product.clause_name
            )
            parent_chunks.append(parent)

            section.metadata = {
                "product_id": product.id,
                "parent_id": str(parent.id),
            }
            children = self._child_splitter.split_documents([section])
            section_path_header = "\n".join(section_path) + "\n"
            for c in children:
                c.page_content = section_path_header + c.page_content

            child_chunks.extend(children)

        return parent_chunks, child_chunks

    def close(self):
        self._mineru.close()
        self._vector_store.client.close()






