"""User-owned demo plans. Lock the parent before changing any item."""
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.database import get_session
from app.middleware.auth import CurrentUser

router = APIRouter(prefix="/api/v1/insurance-plans", tags=["保险方案"])


async def load_plan(db, plan_id, owner, item_id=None):
    params = dict(pid=plan_id, uid=owner)
    query = "SELECT * FROM insurance_plans WHERE id=:pid AND user_id=:uid"
    if item_id is not None:
        query += " FOR UPDATE"
    plan = (await db.execute(text(query), params)).mappings().first()
    if not plan:
        raise HTTPException(404, "保险方案不存在")
    if item_id is not None:
        updated = await db.execute(text("""
            UPDATE insurance_plan_items SET status='insured', updated_at=CURRENT_TIMESTAMP
            WHERE plan_id=:pid AND id=:iid RETURNING id
        """), dict(params, iid=item_id))
        if updated.scalar_one_or_none() is None:
            raise HTTPException(404, "方案产品不存在")
        plan = (await db.execute(text("""
            UPDATE insurance_plans SET updated_at=CURRENT_TIMESTAMP, status=CASE
                WHEN EXISTS (SELECT 1 FROM insurance_plan_items
                             WHERE plan_id=:pid AND status='uninsured')
                THEN 'applying' ELSE 'insured' END
            WHERE id=:pid AND user_id=:uid RETURNING *
        """), params)).mappings().one()
    items = await db.execute(text("""
        SELECT i.*, p.name, p.category, p.insurer, p.image_url, p.min_premium
        FROM insurance_plan_items i JOIN products p ON p.id=i.product_id
        WHERE i.plan_id=:pid ORDER BY i.priority, i.id
    """), params)
    return {**plan, "items": [dict(row) for row in items.mappings()]}


@router.get("/{plan_id}")
async def get_plan(plan_id: UUID, user: CurrentUser, db: AsyncSession = Depends(get_session)):
    return await load_plan(db, plan_id, user.id)


@router.patch("/{plan_id}/items/{item_id}/insured")
async def mark_insured(plan_id: UUID, item_id: UUID, user: CurrentUser,
                       db: AsyncSession = Depends(get_session)):
    async with db.begin():
        return await load_plan(db, plan_id, user.id, item_id)


async def save_plan(db, owner, draft):
    # A checkpoint retry reuses the draft UUID.
    pid = UUID(draft["key"])
    result = await db.execute(text("""
        INSERT INTO insurance_plans(id,user_id,plan_name) VALUES (:pid,:uid,:name)
        ON CONFLICT (id) DO NOTHING RETURNING id
    """), dict(pid=pid, uid=owner, name=draft["plan_name"]))
    if result.scalar_one_or_none() is not None:
        for rank, item in enumerate(draft["items"], 1):
            await db.execute(text("""
                INSERT INTO insurance_plan_items(id,plan_id,product_id,priority)
                VALUES (:id,:pid,:product,:rank)
            """), dict(id=uuid4(), pid=pid, product=item["product_id"], rank=rank))
    return await load_plan(db, pid, owner)
