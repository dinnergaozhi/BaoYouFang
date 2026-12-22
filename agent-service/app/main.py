from contextlib import asynccontextmanager
import sys

from psycopg import Error as PsycopgError
from app.core.config import settings
from app.core.logging import configure_logging,get_logger

import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from psycopg_pool import PoolTimeout
from app.core.exceptions import ApplicationError
from app.modules.plans import router as plans_router



# 日志配置
configure_logging(settings.logging.level)
# 获取日志记录器
logger=get_logger(__name__)

async def init_workflow(version, checkpointer):
    if version == "d1":
        from app.agents.orchestrator import init_insurance_agent
        return await init_insurance_agent(checkpointer)
    if version == "e2":
        from app.agents.workflows.graph_e2 import init_e2
        return await init_e2(checkpointer, enable_plans=True)
    if version == "e2.1":
        from app.agents.workflows.graph_e21 import init_e21
        return await init_e21(checkpointer, enable_plans=True)
    raise ValueError(f"未知工作流版本 {version}")


# 初始化生命周期钩子
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("项目运行中，正在初始化")
    from app.infra.database import check_database, close_database
    from app.infra.checkpointer import init_checkpointer, close_checkpointer
    from app.rag import close_rag

    try:
        # 1.初始化数据库连接池
        await check_database()
        # 2.初始化Checkpointer
        check_point=await init_checkpointer()
        # 3.初始化Agent，保存在全局State。进入Fastapi的请求都能共享Agent
        app.state.agent = await init_workflow(settings.app.workflow, check_point)
        logger.info("保险顾问工作流初始化成功", workflow=settings.app.workflow)

        yield
    finally:
        app.state.agent = None
        logger.info("应用关闭中……")
        # 关闭RAG
        close_rag()
        # 关闭数据库连接池
        await close_database()
        # 关闭Checkpointer
        await close_checkpointer()


app = FastAPI(
    title=settings.app.name,
    debug=settings.app.debug,
    lifespan=lifespan,
)

from app.modules.product.router import router as products_router
from app.modules.chat_threads.router import router as chat_threads_router
from app.modules.user.router import router as user_router
from app.modules.chat.router import router as chat_router
app.include_router(products_router)
app.include_router(chat_threads_router)
app.include_router(user_router)
app.include_router(chat_router)
app.include_router(plans_router)


@app.exception_handler(ApplicationError)
async def business_error(request: Request, exc: ApplicationError):
    return JSONResponse({"code": exc.code, "detail": exc.message}, status_code=exc.status_code)


async def unavailable(request: Request | None, exc: Exception):
    logger.error("Dependency failure: %s", type(exc).__name__)
    return JSONResponse({"code": "SERVICE_UNAVAILABLE", "detail": "数据服务暂不可用，请稍后重试"}, status_code=503)


for error in (SQLAlchemyError, PsycopgError, PoolTimeout, OSError, asyncio.TimeoutError):
    app.add_exception_handler(error, unavailable)


async def probe():
    from app.infra.database import check_database
    from app.infra.checkpointer import checkpointer_pool
    await check_database()
    async with checkpointer_pool.connection() as conn:
        await conn.execute("SELECT 1")


@app.get("/ready")
async def ready():
    try:
        if getattr(app.state, "agent", None) is None:
            raise RuntimeError("agent")
        await asyncio.wait_for(probe(), timeout=3)
    except Exception as exc:
        return await unavailable(None, exc)
    return {"status": "ready", "workflow": settings.app.workflow}


# 测试接口，健康检查
@app.get("/health",summary="健康检测端口")
async def healthy()->dict[str,str]:
    return {"status":"OK"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app="app.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=False,
        loop=(
            "asyncio:SelectorEventLoop"
            if sys.platform=="win32"
            else "auto"
        )
    )
