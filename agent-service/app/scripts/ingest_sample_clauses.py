"""Rebuild the synthetic test corpus locally in a fresh Milvus collection."""
import asyncio
from hashlib import sha256
from io import BytesIO
import re

from pypdf import PdfReader

from app.core.config import APP_ROOT, settings
from app.infra.clause_pdf import shared_clause_pages
from app.infra.database import AsyncSessionFactory, close_database
from app.modules.product.service import ProductService


def sample_sections(data: bytes, filename: str, product_id: int) -> str:
    pages = shared_clause_pages(data, filename, product_id)
    if pages is None:
        pages = list(enumerate(PdfReader(BytesIO(data)).pages, start=1))
    if len(pages) != 22 or not any(
        marker in pages[0][1].extract_text()
        for marker in ("保险条款测试样本", "合成条款·仅供系统测试·非正式文件")
    ):
        raise ValueError("仅支持合成测试样本")
    sections = []
    for clause, (number, page) in enumerate(pages[2:], start=1):
        lines = [line.strip() for line in page.extract_text().splitlines() if line.strip()]
        match = next((i for i, line in enumerate(lines[:8])
                      if re.fullmatch(rf"第\s*{clause:02}\s*条", line)), None)
        if (
            match is None or len(lines) <= match + 4
            or not lines[match + 2].startswith("适用产品")
            or lines[match + 3] != "条款正文"
        ):
            raise ValueError(f"第 {number} 页格式不符合样本模板")
        sections.append(
            f"# {lines[match]} {lines[match + 1]}（第{number}页）\n"
            + "\n".join(lines[match + 4:])
        )
    return "\n\n".join(sections)


async def main():
    from app.rag import rag_pipeline, vector_store
    from app.rag.repository import ParentChunkRepository

    collection = settings.rag.ollama_collection
    client = vector_store.client
    if client.has_collection(collection):
        raise ValueError("请指定一个尚未使用的 OLLAMA_COLLECTION")
    async with AsyncSessionFactory() as session:
        products = await ProductService(session).list_products()
    parents, children = [], []
    for product in products:
        data = (APP_ROOT / "data" / "kb" / product.clause_name).read_bytes()
        chunks, vectors = rag_pipeline._split_documents(
            sample_sections(data, product.clause_name, product.id), product, sha256(data).hexdigest())
        if len(chunks) != 20 or any(not c.content.strip() for c in chunks):
            raise ValueError(product.name)
        parents.extend(chunks)
        children.extend(vectors)
    print(collection, len(products), len(parents), len(children), flush=True)
    for i in range(0, len(children), 32):
        batch = children[i:i+32]
        vector_store.add_documents(batch)
        print("indexed", i + len(batch), flush=True)
    client.flush(collection)
    rows = client.query(collection, filter="product_id >= 0",
                        output_fields=["parent_id", "version", "product_id", "document_id"],
                        limit=len(children)+1)
    if len(rows) != len(children) or {
        (r["parent_id"], r["version"], r["product_id"], r["document_id"]) for r in rows
    } != {(str(c.id), c.version, c.product_id, c.clause_name) for c in parents}:
        raise RuntimeError("向量与父块不匹配，保留旧父块")
    async with AsyncSessionFactory.begin() as session:
        repo = ParentChunkRepository(session)
        for product in products:
            await repo.delete_by_product(product.id)
        repo.add_all(parents)
    print("committed", len(parents), collection)
    rag_pipeline.close()
    await close_database()


if __name__ == "__main__":
    asyncio.run(main())
