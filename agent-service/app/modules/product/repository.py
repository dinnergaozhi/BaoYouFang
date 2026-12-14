from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .models import Product


class ProductRepository:

    def __init__(self, session:AsyncSession):
        self.session = session

    async def query_by_category(self, category: str | None = None) -> list[Product]:
        conditions = [Product.status == 'active',]
        if category:
            conditions.append(Product.category == category)
        result = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(Product.id.asc())
        )

        return result.all()

    async def find_candidates(
            self,
            categories: list[str],
            premium_min: Decimal | None,
            limit_per_category:int,
    )->list[Product]:
        candidate_products: list[Product] = []
        for category in dict.fromkeys(categories):
            conditions = [
                Product.status == "active",
                Product.category == category
            ]
            if premium_min is not None:
                conditions.append(Product.min_premium <= premium_min)
            products = await self.session.scalars(
                select(Product)
                .where(*conditions)
                .order_by(
                    Product.min_premium.asc().nullslast(),
                    Product.id.asc()
                )
                .limit(limit_per_category)
            )
            candidate_products.extend(products)
        return candidate_products

    async def query_limited_by_category(
            self,
            category: str,
            premium_min: Decimal | None,
            limit: int,
    )->list[Product]:
        # 使用 conditions 可选查询
        conditions = [
            Product.status == "active",
            Product.category == category,
            ]
        if premium_min is not None:
            conditions.append(Product.min_premium < premium_min)

        products = await self.session.scalars(
            select(Product)
            .where(*conditions)
            .order_by(
                Product.min_premium.asc().nullslast(),
                Product.id.asc(),
            )
            .limit(limit)
        )
        return products.all()