from contextlib import asynccontextmanager
import sys

from app.core.config import settings
from app.core.logging import configure_logging,get_logger

from fastapi import FastAPI



# 日志配置
configure_logging(settings.logging.level)
# 获取日志记录器
logger=get_logger(__name__)

# 初始化生命周期钩子
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("项目运行中，正在初始化")
    from app.infra.database import check_database, close_database
    from app.infra.checkpointer import init_checkpointer, close_checkpointer
    from app.agents.insurance_advisor import init_insurance_advisor
    from app.rag import close_rag

    try:
        # 1.初始化数据库连接池
        await check_database()
        # 2.初始化Checkpointer
        check_point=await init_checkpointer()
        # 3.初始化Agent，保存在全局State。进入Fastapi的请求都能共享Agent
        app.state.agent=await init_insurance_advisor(check_point)

        yield
    finally:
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

# 测试接口，健康检查
@app.get("/health",summary="健康检测端口")
async def healthy()->dict[str,str]:
    logger.info("健康检测接口调用")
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
