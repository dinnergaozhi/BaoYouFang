from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.core.config import settings
from app.core.logging import get_logger

CHECKPOINTER_URL = settings.db.get_checkpointer_url

logger = get_logger(__name__)

checkpointer_pool = AsyncConnectionPool(
    conninfo=CHECKPOINTER_URL,
    min_size=2,
    max_size=10,
    kwargs={
        "autocommit":True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
    },
    open=False,
)

async def init_checkpointer() -> AsyncPostgresSaver:
    await checkpointer_pool.open()
    await checkpointer_pool.wait()

    checkpointer = AsyncPostgresSaver(checkpointer_pool)
    await checkpointer.setup()
    logger.info("checkpointer初始化成功")
    return checkpointer

async def close_checkpointer() -> None:
    await checkpointer_pool.close()
    logger.info("checkpointer连接池关闭")