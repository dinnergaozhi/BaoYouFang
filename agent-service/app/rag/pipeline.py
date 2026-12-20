from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from langchain_core.documents import Document
from langchain_milvus import Milvus
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfWriter

from app.core.config import settings, APP_ROOT
from app.infra.clause_pdf import shared_clause_pages
from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.rag.mineru_client import RetryingMinerU
from app.rag.models import ParentChunk
from app.rag.repository import ParentChunkRepository


class RagPipeline:

    def __init__(self, vector_store: Milvus):
        self._mineru = RetryingMinerU(
            settings.rag.mineru_token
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
        data = file_path.read_bytes()
        version = sha256(data).hexdigest()
        pages = shared_clause_pages(data, product.clause_name, product.id)
        if pages is None:
            markdown = self._parse_document(str(file_path))
        else:
            # Only upload this product's pages to MinerU, keeping the original document ID.
            writer = PdfWriter()
            for _, page in pages:
                writer.add_page(page)
            with TemporaryDirectory(prefix="anxin-clause-") as directory:
                selected_pdf = Path(directory) / file_path.name
                writer.write(selected_pdf)
                markdown = self._parse_document(str(selected_pdf))
        if not markdown or not markdown.strip():
            raise ValueError(f"产品 {product.id} 的条款解析结果为空：{product.clause_name}")
        # 切分文档
        parent_chunks, child_chunks = self._split_documents(markdown, product, version)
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
        return result.markdown

    def _split_documents(
            self,
            markdown: str | list[str | dict[Any, Any]],
            product: Product,
            version: str,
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
                version=version,
                clause_name=product.clause_name
            )
            parent_chunks.append(parent)

            section.metadata = {
                "product_id": product.id,
                "parent_id": str(parent.id),
                "document_id": product.clause_name,
                "version": version,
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
