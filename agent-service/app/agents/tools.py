from decimal import Decimal

from fastapi.encoders import jsonable_encoder
from langchain.tools import tool

from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.modules.product.service import ProductService
from app.rag.models import ParentChunk


@tool
async def query_candidate_products(
        categories: list[str],
        premium_min: Decimal | None = None,
        limit_per_category: int = 5
):
    """根据险种和保费条件查询可用于推荐的候选保险产品，当用户咨询具体保险产品或需要保险产品推荐时使用

    Args:
        categories:产品分类列表，可选值为 medical, critical_illness, life, accident
        premium_min: 最低保费上限，可选参数，只返回保费小于该值的产品
        limit_per_category: 每个险种最多返回的产品数量，可选参数，默认值 5
    """
    async with AsyncSessionFactory() as session:
        # 初始化service
        service = ProductService(session)

        products: list[Product] = await service.list_candidates(categories, premium_min, limit_per_category)

        return jsonable_encoder(products)

@tool
async def retrieve_insurance_clause(
        query: str,
        k: int,
        product_id: int,
):
    """查询指定保险产品的条款内容

    Args:
        query: 需要从保险条款中查询的问题
        k: 返回的文档的数量
        product_id: 保险产品ID
    """
    from app.rag import retriever

    chunks: list[ParentChunk] = await retriever.retrieve(query, k, product_id)

    results = [
        f"section_path: {chunk.section_path}\n content: {chunk.content}"
        for chunk in chunks
    ]

    return results













