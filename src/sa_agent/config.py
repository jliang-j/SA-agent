
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model: str = Field(validation_alias="MODEL_NAME")
    api_key: str = Field(validation_alias="API_KEY")
    base_url: str = Field(validation_alias="BASE_URL")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    embedding_model: str = Field(
        validation_alias="EMBEDDING_MODEL",
    )
    # 向量模型可与对话模型来自不同平台；不填时沿用上面的 API_KEY / BASE_URL。
    embedding_base_url: str | None = Field(default=None, validation_alias="EMBEDDING_BASE_URL")
    embedding_api_key: str | None = Field(default=None, validation_alias="EMBEDDING_API_KEY")
    # 单次请求最多嵌入多少条文本；部分平台限制为 20 或更小。
    embedding_batch_size: int = Field(
        default=10, ge=1, le=1000, validation_alias="EMBEDDING_BATCH_SIZE",
    )
    # 单次远程调用的超时与最大尝试次数；重试由 core.retry 统一负责。
    request_timeout: float = Field(default=60.0, gt=0, validation_alias="REQUEST_TIMEOUT")
    max_attempts: int = Field(default=3, ge=1, validation_alias="MODEL_MAX_ATTEMPTS")
    # 访问控制：不配置密钥时仅限本地开发；配置后所有业务接口要求 X-API-Key。
    api_access_key: str | None = Field(default=None, validation_alias="API_ACCESS_KEY")
    rate_limit_per_minute: int = Field(default=30, ge=1, validation_alias="RATE_LIMIT_PER_MINUTE")

settings = Settings()
