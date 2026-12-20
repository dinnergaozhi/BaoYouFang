from decimal import Decimal

from fastapi.encoders import jsonable_encoder
from langchain.tools import tool

from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.modules.product.resolver import ProductResolver
from app.modules.product.service import ProductService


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
        product_name: str,
        k: int = 5,
):
    """按产品名称查询条款，工具自动解析产品编号。不要猜编号或向用户索要编号。
    ambiguous 时列出 candidates 追问版本，not_found 时请用户核对全名。没有条款证据时不得编造。

    Args:
        query: 需要从保险条款中查询的问题
        product_name: 从用户或对话历史提取的产品名，保留年份和版本，不要传整句问题或自行添加版本
        k: 返回的文档的数量
    """
    async with AsyncSessionFactory() as session:
        products = await ProductService(session).list_products()
        resolution = ProductResolver(products).resolve(product_name)
    if resolution.product_id is None:
        return {"status": resolution.status, "candidates": list(resolution.candidates)}

    from app.agents.evidence import collect
    product = next(p for p in products if p.id == resolution.product_id)
    return await collect(query, k, product.id, product.clause_name)
