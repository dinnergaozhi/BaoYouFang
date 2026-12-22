import os
from pathlib import Path

from typing import Literal

from pydantic import Field, computed_field, field_validator, PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict

# 以当前文件为基准，向上找2级父目录
APP_ROOT = Path(__file__).resolve().parents[2]

class EnvSettings(BaseSettings):
    """公共settings，配置.env文件位置"""
    model_config = SettingsConfigDict(
        env_file=(APP_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

class JWTSettings(EnvSettings):
    jwt_secret: str = Field(alias="JWT_SECRETE")
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7

class RAGSettings(EnvSettings):
    ollama_collection: str = Field(default="insurance_collection_ollama", alias="OLLAMA_COLLECTION")
    """RAG相关配置"""
    mineru_token: str = Field(alias="MINERU_TOKEN")
    milvus_host: str = Field(alias="MILVUS_HOST", default="localhost")
    milvus_port: str = Field(alias="MILVUS_PORT", default="19530")
    embedding_api_key: str = Field(alias="EMBEDDING_API_KEY")
    embedding_model: str = Field(alias="EMBEDDING_MODEL", default="Qwen3-Embedding")
    embedding_base_url: str = Field(alias="EMBEDDING_BASE_URL", default="https://cn-beijing.maas.qianwenaiapi.com/api/v1")

    # reranker 相关配置（同济 agi 网关，模型 Qwen3-Reranker）。
    # 重要：Milvus 的 vllm provider 请求的是 {endpoint}/rerank，且请求体里不含 model 字段，
    # 而同济网关 /v1/rerank 强制要求 model 且只认 "Qwen3-Reranker"。
    # 因此实际链路是：Milvus -> deploy/rerank-proxy（补 model、改路径）-> 同济网关。
    # 这里的 endpoint 是「Milvus 容器视角」的地址，不是 agent-service 视角：
    #   - compose 内的 rerank-proxy：http://rerank-proxy:8000
    #   - 若在宿主机上跑代理：http://host.docker.internal:8000
    reranker_base_url: str = Field(alias="RERANKER_BASE_URL", default="http://rerank-proxy:8000")
    reranker_model: str = Field(alias="RERANKER_MODEL", default="Qwen3-Reranker")
    reranker_api_key: str = Field(alias="RERANKER_API_KEY", default="")
    # Milvus 里定义的凭证名（deploy/milvus/milvus.yaml 的 credential 段）
    reranker_credential: str = Field(alias="RERANKER_CREDENTIAL", default="reranker_apikey")

    @computed_field
    @property
    def milvus_url(self) -> str:
        return f"http://{self.milvus_host}:{self.milvus_port}"

    @computed_field
    @property
    def reranker_endpoint(self) -> str:
        """规范化 reranker 地址：Milvus 会自己拼 /rerank，这里去掉末尾斜杠和多余的 /v1。"""
        base = self.reranker_base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        if base.endswith("/rerank"):
            base = base[: -len("/rerank")]
        return base

class AppSettings(EnvSettings):
    """应用相关配置"""
    name: str = Field(alias="APP_NAME")
    workflow: Literal["d1", "e2", "e2.1"] = Field(default="d1", alias="AGENT_WORKFLOW")

    @field_validator("workflow", mode="before")
    @classmethod
    def normalize_workflow(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    host: str = Field(alias="APP_HOST", default="127.0.0.1")
    port: int = Field(alias="APP_PORT", default=8001)
    debug: bool = Field(alias="APP_DEBUG", default=False, description="是否开启FastAPI的DEBUG模式")

class DatabaseSettings(EnvSettings):
    """数据库相关配置"""
    host: str = Field(alias="DB_HOST", default="localhost")
    port: int = Field(alias="DB_PORT", default=5432)
    name: str = Field(alias="DB_NAME", default="insurance")
    user: str = Field(alias="DB_USER", default="insurance")
    password: str = Field(alias="DB_PASSWORD")
    echo: bool = Field(alias="DB_ECHO", default=False)
    pool_size: int = Field(alias="DB_POOL_SIZE", default=5)
    max_overflow: int = Field(alias="DB_MAX_OVERFLOW", default=10)
    pool_recycle: int = Field(alias="DB_POOL_RECYCLE", default=1800)

    def build_url(self, scheme: str) -> str:
        # 自动拼接url路径
        return PostgresDsn.build(
            scheme=scheme,
            host=self.host,
            port=self.port,
            username=self.user,
            password=self.password,
        ).encoded_string()

    @computed_field
    @property
    def get_url(self) -> str:
        return self.build_url("postgresql+asyncpg")

    @computed_field
    @property
    def get_checkpointer_url(self) -> str:
        return self.build_url("postgresql")


class LLMSettings(EnvSettings):
    """模型相关配置"""
    api_key: str = Field(alias="DEEPSEEK_API_KEY")
    chat_model: str = Field(alias="CHAT_MODEL", default="DeepSeek-V4.1-Flash")
    base_url: str = Field(alias="BASE_URL", default="https://agi.tongji.edu.cn/v1")

class LoggingSettings(EnvSettings):
    """日志相关配置"""
    level: str = Field(alias="LOGGING_LEVEL", default="INFO")

class Settings(BaseSettings):
    app: AppSettings = Field(default_factory=AppSettings)
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    jwt: JWTSettings = Field(default_factory=JWTSettings)

# 直接初始化 Settings 类
settings = Settings()
